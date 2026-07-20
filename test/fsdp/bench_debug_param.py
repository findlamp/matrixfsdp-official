#!/usr/bin/env python3
"""Step-by-step parameter debug for MatrixFSDP vs a reference mode.

This torchrun-friendly diagnostic focuses on one parameter and logs where two
training modes first diverge: reduced loss, reconstructed full gradients,
parameter updates, and optimizer state.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "test", "fsdp"))

import bench_fsdp2_compare as B  # noqa: E402
from matrix_fsdp import DataParallelMeshDims, MatrixFSDPOptimizer  # noqa: E402


DEFAULT_REFERENCE = "ddp_muon_tuned"
DEFAULT_CANDIDATE = "matrix_owner_muon_role_greedy_custom_collective_manual_muon"
DEFAULT_DEBUG_PARAM = "stack.norm.weight"


@dataclass
class StepTrace:
    local_loss: torch.Tensor
    avg_loss: torch.Tensor
    before: torch.Tensor
    grad: torch.Tensor
    update: torch.Tensor
    after: torch.Tensor
    exp_avg: torch.Tensor
    exp_avg_sq: torch.Tensor
    param_dtype_code: int
    grad_dtype_code: int
    exp_avg_dtype_code: int
    exp_avg_sq_dtype_code: int
    local_param_numel: int
    local_state_numel: int


def _set_deterministic_flags(enabled: bool) -> None:
    if not enabled:
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _make_mesh_and_dims(args: argparse.Namespace, world: int):
    if args.shard and args.shard != world and world % args.shard == 0:
        replicate = world // args.shard
        mesh = init_device_mesh(
            args.device,
            (replicate, args.shard),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        return mesh, DataParallelMeshDims(shard="dp_shard", replicate="dp_replicate"), args.shard
    mesh = init_device_mesh(args.device, (world,), mesh_dim_names=("dp_shard",))
    return mesh, None, world


def _dtype_code(dtype: torch.dtype | None) -> int:
    table = {
        torch.float64: 1,
        torch.float32: 2,
        torch.bfloat16: 3,
        torch.float16: 4,
        torch.float8_e4m3fn if hasattr(torch, "float8_e4m3fn") else torch.float16: 5,
    }
    if dtype is None:
        return 0
    return table.get(dtype, 99)


def _code_dtype(code: int) -> str:
    return {
        0: "none",
        1: "float64",
        2: "float32",
        3: "bfloat16",
        4: "float16",
        5: "float8_e4m3fn",
        99: "other",
    }.get(code, f"unknown{code}")


def _stats(prefix: str, tensor: torch.Tensor) -> dict[str, str]:
    tensor = tensor.detach().to(dtype=torch.float32).reshape(-1)
    if tensor.numel() == 0:
        return {
            f"{prefix}_numel": "0",
            f"{prefix}_mean": "0",
            f"{prefix}_rms": "0",
            f"{prefix}_max_abs": "0",
            f"{prefix}_min": "0",
            f"{prefix}_max": "0",
        }
    return {
        f"{prefix}_numel": str(int(tensor.numel())),
        f"{prefix}_mean": f"{tensor.mean().item():.9g}",
        f"{prefix}_rms": f"{tensor.square().mean().sqrt().item():.9g}",
        f"{prefix}_max_abs": f"{tensor.abs().max().item():.9g}",
        f"{prefix}_min": f"{tensor.min().item():.9g}",
        f"{prefix}_max": f"{tensor.max().item():.9g}",
    }


def _diff_stats(prefix: str, candidate: torch.Tensor, reference: torch.Tensor) -> dict[str, str]:
    diff = candidate.detach().to(dtype=torch.float32).reshape(-1) - reference.detach().to(dtype=torch.float32).reshape(-1)
    return _stats(prefix, diff)


def _format_row(kind: str, fields: dict[str, object]) -> str:
    return kind + " " + " ".join(f"{key}={value}" for key, value in fields.items())


def _named_params(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {
        B._normalize_param_fqn(name): param
        for name, param in model.named_parameters(remove_duplicate=True)
    }


def _full_named_param_values(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | MatrixFSDPOptimizer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    matrix_runtime = B._matrix_runtime_from_optimizer(optimizer)
    if matrix_runtime is None:
        return _full_named_param_values_from_model(model, device)
    return _full_named_param_values_from_matrix(model, matrix_runtime, device)


def _full_named_param_values_from_model(model: torch.nn.Module, device: torch.device) -> dict[str, torch.Tensor]:
    values: dict[str, torch.Tensor] = {}
    seen_param_ids: set[int] = set()
    for name, param in model.named_parameters(remove_duplicate=True):
        if id(param) in seen_param_ids:
            continue
        seen_param_ids.add(id(param))
        value = param.detach()
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        if hasattr(value, "to_local") and not isinstance(value, torch.Tensor):
            value = value.to_local()
        values[B._normalize_param_fqn(name)] = value.to(device=device, dtype=torch.float32).reshape(-1).clone()
    return values


def _full_named_param_values_from_matrix(
    model: torch.nn.Module,
    optimizer: object,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    full_fqn_by_param_id = {
        id(param): B._normalize_param_fqn(name)
        for name, param in model.named_parameters(remove_duplicate=True)
    }
    values: dict[str, torch.Tensor] = {}
    managed_fqns: set[str] = set()
    for unit in optimizer.runtime_param_groups:
        flat_buffer = unit.flat_buffer
        if flat_buffer is None:
            continue
        local_shard = flat_buffer.local_shard
        views_by_fqn: dict[str, list[object]] = {}
        for view in flat_buffer.local_param_views:
            views_by_fqn.setdefault(view.managed_param.fqn, []).append(view)
        for managed_param in unit.managed_params:
            fqn = full_fqn_by_param_id.get(id(managed_param.param), B._normalize_param_fqn(managed_param.fqn))
            managed_fqns.add(fqn)
            full_value = torch.zeros(managed_param.numel, device=device, dtype=torch.float32)
            if local_shard is not None:
                for view in views_by_fqn.get(managed_param.fqn, ()):
                    full_value[view.param_start : view.param_end] = local_shard[
                        view.shard_start : view.shard_end
                    ].detach().to(device=device, dtype=torch.float32)
            if dist.is_initialized() and unit.group is not None:
                dist.all_reduce(full_value, group=unit.group, op=dist.ReduceOp.SUM)
            values[fqn] = full_value

    for name, param in model.named_parameters(remove_duplicate=True):
        normalized_name = B._normalize_param_fqn(name)
        if normalized_name in managed_fqns:
            continue
        values[normalized_name] = param.detach().to(device=device, dtype=torch.float32).reshape(-1).clone()
    return values


def _empty_like_target(target: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(target, dtype=torch.float32)


def _target_state_vectors(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | MatrixFSDPOptimizer,
    param_name: str,
    target_template: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    param = _named_params(model).get(param_name)
    exp_avg = _empty_like_target(target_template)
    exp_avg_sq = _empty_like_target(target_template)
    exp_avg_dtype_code = 0
    exp_avg_sq_dtype_code = 0
    local_state_numel = 0
    if param is not None:
        state = _optimizer_state_for_param(optimizer, param)
        avg = state.get("exp_avg") if state is not None else None
        avg_sq = state.get("exp_avg_sq") if state is not None else None
        if isinstance(avg, torch.Tensor):
            exp_avg_dtype_code = _dtype_code(avg.dtype)
            local_state_numel += int(avg.numel())
            if avg.numel() == target_template.numel():
                exp_avg.copy_(avg.detach().to(device=device, dtype=torch.float32).reshape(-1))
        if isinstance(avg_sq, torch.Tensor):
            exp_avg_sq_dtype_code = _dtype_code(avg_sq.dtype)
            local_state_numel += int(avg_sq.numel())
            if avg_sq.numel() == target_template.numel():
                exp_avg_sq.copy_(avg_sq.detach().to(device=device, dtype=torch.float32).reshape(-1))

    if isinstance(optimizer, MatrixFSDPOptimizer) and dist.is_initialized():
        dist.all_reduce(exp_avg, op=dist.ReduceOp.SUM)
        dist.all_reduce(exp_avg_sq, op=dist.ReduceOp.SUM)
        dtype_codes = torch.tensor([exp_avg_dtype_code, exp_avg_sq_dtype_code], device=device, dtype=torch.int64)
        dist.all_reduce(dtype_codes, op=dist.ReduceOp.MAX)
        exp_avg_dtype_code = int(dtype_codes[0].item())
        exp_avg_sq_dtype_code = int(dtype_codes[1].item())
    return exp_avg, exp_avg_sq, exp_avg_dtype_code, exp_avg_sq_dtype_code, local_state_numel


def _optimizer_state_for_param(
    optimizer: torch.optim.Optimizer | MatrixFSDPOptimizer,
    param: torch.nn.Parameter,
) -> dict[str, object]:
    inner = optimizer.optimizer if isinstance(optimizer, MatrixFSDPOptimizer) else optimizer
    candidates = [inner]
    adamw = getattr(inner, "_adamw", None)
    if adamw is not None:
        candidates.append(adamw)
    adamw = getattr(inner, "adamw", None)
    if adamw is not None:
        candidates.append(adamw)
    materialized = getattr(inner, "_optimizer", None)
    if materialized is not None:
        candidates.append(materialized)
    for candidate in candidates:
        state = getattr(candidate, "state", None)
        if state is not None and param in state:
            return state[param]
    return {}


def _local_param_info(model: torch.nn.Module, param_name: str) -> tuple[int, int, int]:
    param = _named_params(model).get(param_name)
    if param is None:
        return 0, 0, 0
    grad = param.grad
    return int(param.numel()), _dtype_code(param.dtype), _dtype_code(grad.dtype if grad is not None else None)


def _run_mode_trace(
    mode: str,
    config: B.FSDP2CompareConfig,
    mesh,
    device: torch.device,
    param_name: str,
    seed: int,
) -> list[StepTrace]:
    torch.manual_seed(seed)
    if config.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = B._make_model(config).to(device=device, dtype=B._torch_dtype(config))
    model, optimizer = B._prepare_mode(mode, model, mesh, config)
    input_seed = seed + 1 + (dist.get_rank() if config.distinct_rank_inputs and dist.is_initialized() else 0)
    torch.manual_seed(input_seed)
    x, target = B._make_inputs(config, device)

    traces: list[StepTrace] = []
    for _step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        before_values = _full_named_param_values(model, optimizer, device)
        if param_name not in before_values:
            raise KeyError(f"Parameter {param_name!r} not found in mode {mode}.")
        before = before_values[param_name]

        loss = B._model_loss(model, x, target)
        local_loss = loss.detach().float().clone()
        avg_loss = local_loss.clone()
        dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
        loss.backward()

        grad_values = B._full_named_param_grads(model, optimizer, device)
        grad = grad_values[param_name]
        local_param_numel, param_dtype_code, grad_dtype_code = _local_param_info(model, param_name)

        optimizer.step()
        after = _full_named_param_values(model, optimizer, device)[param_name]
        update = after - before
        exp_avg, exp_avg_sq, exp_avg_dtype_code, exp_avg_sq_dtype_code, local_state_numel = _target_state_vectors(
            model,
            optimizer,
            param_name,
            after,
            device,
        )

        traces.append(
            StepTrace(
                local_loss=local_loss.detach().cpu(),
                avg_loss=avg_loss.detach().cpu(),
                before=before.detach().cpu(),
                grad=grad.detach().cpu(),
                update=update.detach().cpu(),
                after=after.detach().cpu(),
                exp_avg=exp_avg.detach().cpu(),
                exp_avg_sq=exp_avg_sq.detach().cpu(),
                param_dtype_code=param_dtype_code,
                grad_dtype_code=grad_dtype_code,
                exp_avg_dtype_code=exp_avg_dtype_code,
                exp_avg_sq_dtype_code=exp_avg_sq_dtype_code,
                local_param_numel=local_param_numel,
                local_state_numel=local_state_numel,
            )
        )
    B._synchronize(config.device)
    optimizer.zero_grad(set_to_none=True)
    return traces


def _emit_debug_rows(
    *,
    rank: int,
    reference_mode: str,
    candidate_mode: str,
    reference: list[StepTrace],
    candidate: list[StepTrace],
    param_name: str,
    log_path: str,
    overwrite: bool,
) -> None:
    rows = [
        "# DEBUGROW fields: mode step local_loss avg_loss local_param_numel local_state_numel param_dtype grad_dtype exp_avg_dtype exp_avg_sq_dtype before/grad/update/after/exp_avg/exp_avg_sq stats",
        "# DIFFROW fields: step local_loss_abs_diff local_loss_max_abs_diff avg_loss_abs_diff before/grad/update/after/exp_avg/exp_avg_sq diff stats",
    ]
    local_loss_diffs = [
        abs(float(cand.local_loss.item()) - float(ref.local_loss.item()))
        for ref, cand in zip(reference, candidate, strict=True)
    ]
    local_loss_diff_tensor = torch.tensor(local_loss_diffs, dtype=torch.float32)
    if dist.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        local_loss_diff_tensor = local_loss_diff_tensor.to(device=device)
        dist.all_reduce(local_loss_diff_tensor, op=dist.ReduceOp.MAX)
        local_loss_diff_tensor = local_loss_diff_tensor.cpu()

    for mode, trace in ((reference_mode, reference), (candidate_mode, candidate)):
        for step, item in enumerate(trace):
            fields: dict[str, object] = {
                "mode": mode,
                "step": step,
                "param": param_name,
                "local_loss": f"{float(item.local_loss.item()):.9g}",
                "avg_loss": f"{float(item.avg_loss.item()):.9g}",
                "local_param_numel": item.local_param_numel,
                "local_state_numel": item.local_state_numel,
                "param_dtype": _code_dtype(item.param_dtype_code),
                "grad_dtype": _code_dtype(item.grad_dtype_code),
                "exp_avg_dtype": _code_dtype(item.exp_avg_dtype_code),
                "exp_avg_sq_dtype": _code_dtype(item.exp_avg_sq_dtype_code),
            }
            fields.update(_stats("before", item.before))
            fields.update(_stats("grad", item.grad))
            fields.update(_stats("update", item.update))
            fields.update(_stats("after", item.after))
            fields.update(_stats("exp_avg", item.exp_avg))
            fields.update(_stats("exp_avg_sq", item.exp_avg_sq))
            rows.append(_format_row("DEBUGROW", fields))

    for step, (ref, cand) in enumerate(zip(reference, candidate, strict=True)):
        fields = {
            "step": step,
            "param": param_name,
            "reference": reference_mode,
            "candidate": candidate_mode,
            "local_loss_abs_diff": f"{abs(float(cand.local_loss.item()) - float(ref.local_loss.item())):.9g}",
            "local_loss_max_abs_diff": f"{float(local_loss_diff_tensor[step].item()):.9g}",
            "avg_loss_abs_diff": f"{abs(float(cand.avg_loss.item()) - float(ref.avg_loss.item())):.9g}",
            "ref_local_loss": f"{float(ref.local_loss.item()):.9g}",
            "cand_local_loss": f"{float(cand.local_loss.item()):.9g}",
            "ref_avg_loss": f"{float(ref.avg_loss.item()):.9g}",
            "cand_avg_loss": f"{float(cand.avg_loss.item()):.9g}",
        }
        fields.update(_diff_stats("before_diff", cand.before, ref.before))
        fields.update(_diff_stats("grad_diff", cand.grad, ref.grad))
        fields.update(_diff_stats("update_diff", cand.update, ref.update))
        fields.update(_diff_stats("after_diff", cand.after, ref.after))
        fields.update(_diff_stats("exp_avg_diff", cand.exp_avg, ref.exp_avg))
        fields.update(_diff_stats("exp_avg_sq_diff", cand.exp_avg_sq, ref.exp_avg_sq))
        rows.append(_format_row("DIFFROW", fields))

    if rank == 0:
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            mode = "w" if overwrite else "a"
            with open(log_path, mode, encoding="utf-8") as log_file:
                for row in rows:
                    log_file.write(row + "\n")
        for row in rows[:4]:
            print(row, flush=True)
        if len(rows) > 4:
            print(rows[-1], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Focused MatrixFSDP vs reference parameter debug.")
    parser.add_argument("--reference-mode", default=DEFAULT_REFERENCE)
    parser.add_argument("--candidate-mode", default=DEFAULT_CANDIDATE)
    parser.add_argument("--debug-param", default=DEFAULT_DEBUG_PARAM)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--model", choices=("mlp", "transformer", "transformer_split_qkv", "decoder_lm"), default="decoder_lm")
    parser.add_argument("--unit", choices=("linear", "block"), default="block")
    parser.add_argument("--vocab", type=int, default=50257)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--optimizer", choices=("sgd", "adamw", "muon"), default="muon")
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distinct-rank-inputs", action="store_true", default=True)
    parser.add_argument("--same-rank-inputs", dest="distinct_rank_inputs", action="store_false")
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--log", default="results/m3_debug_param.txt")
    parser.add_argument("--overwrite-log", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)

    _set_deterministic_flags(args.deterministic)
    dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")
    mesh, dp_dims, cfg_world = _make_mesh_and_dims(args, world)
    config = B.FSDP2CompareConfig(
        world_size=cfg_world,
        device=args.device,
        model=args.model,
        unit=args.unit,
        layers=args.layers,
        hidden=args.hidden,
        intermediate=args.intermediate,
        heads=args.heads,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        dtype=args.dtype,
        optimizer=args.optimizer,
        activation_checkpoint=args.activation_checkpoint,
        steps=args.steps,
        dp_mesh_dims=dp_dims,
        vocab=args.vocab,
        distinct_rank_inputs=args.distinct_rank_inputs,
    )
    try:
        reference = _run_mode_trace(args.reference_mode, config, mesh, device, args.debug_param, args.seed)
        candidate = _run_mode_trace(args.candidate_mode, config, mesh, device, args.debug_param, args.seed)
        _emit_debug_rows(
            rank=rank,
            reference_mode=args.reference_mode,
            candidate_mode=args.candidate_mode,
            reference=reference,
            candidate=candidate,
            param_name=args.debug_param,
            log_path=args.log,
            overwrite=args.overwrite_log,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
