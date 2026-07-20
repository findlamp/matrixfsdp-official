#!/usr/bin/env python3
"""Short-run numerical equivalence check for paper experiments.

This is torchrun-friendly: one process per rank, one process group, and no
local mp.spawn. It compares a full-matrix DDP/FSDP2 Muon reference against
MatrixFSDP owner-Muon under the same initialization and fixed input stream,
then logs a single EQROW with max loss/output/gradient differences.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "test", "fsdp"))

import bench_fsdp2_compare as B  # noqa: E402
from matrix_fsdp import DataParallelMeshDims  # noqa: E402


DEFAULT_REFERENCE = "ddp_muon_tuned"
DEFAULT_CANDIDATE = "matrix_owner_muon_role_greedy_custom_collective_manual_muon"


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


def _format_eqrow(row: dict[str, object]) -> str:
    return "EQROW " + " ".join(f"{key}={value}" for key, value in row.items())


def _write_log(path: str, lines: list[str], *, overwrite: bool) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    mode = "w" if overwrite else "a"
    try:
        with open(path, mode, encoding="utf-8") as log_file:
            for line in lines:
                log_file.write(line + "\n")
    except OSError as exc:
        print(f"[m3check] warning: could not write log {path!r}: {exc}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Short-run MatrixFSDP vs DDP/FSDP2 Muon equivalence check.")
    parser.add_argument("--reference-mode", default=DEFAULT_REFERENCE)
    parser.add_argument("--candidate-mode", default=DEFAULT_CANDIDATE)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--shard", type=int, default=0, help="HSDP shard width; 0 means full world.")
    parser.add_argument("--model", choices=("mlp", "transformer", "transformer_split_qkv", "decoder_lm"), default="decoder_lm")
    parser.add_argument("--unit", choices=("linear", "block"), default="block")
    parser.add_argument("--vocab", type=int, default=50257)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--optimizer", choices=("sgd", "adamw", "muon"), default="muon")
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distinct-rank-inputs", action="store_true", default=True)
    parser.add_argument("--same-rank-inputs", dest="distinct_rank_inputs", action="store_false")
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--log", default="results/m3_correctness.txt")
    parser.add_argument("--overwrite-log", action="store_true")
    parser.add_argument("--json", default="", help="Optional rank-0 JSON output path.")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)

    _set_deterministic_flags(args.deterministic)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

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
        reference_losses, reference_output, reference_grads = B._run_mode_trace(
            args.reference_mode,
            config,
            mesh,
            device,
        )
        candidate_losses, candidate_output, candidate_grads = B._run_mode_trace(
            args.candidate_mode,
            config,
            mesh,
            device,
        )

        loss_diffs = (candidate_losses - reference_losses).abs()
        local_loss_diff = loss_diffs.max()
        local_loss_step = loss_diffs.argmax().to(device=device, dtype=torch.long).reshape(1)
        output_diff = (candidate_output - reference_output).abs().max()
        grad_abs_diff, grad_rel_diff, grad_checked_count, local_mismatch_names = B._max_named_grad_diffs(
            reference_grads,
            candidate_grads,
            device,
        )
        local_grad_index = torch.tensor(
            [B._max_named_grad_diff_index(reference_grads, candidate_grads)],
            device=device,
            dtype=torch.long,
        )
        local_grad_abs = grad_abs_diff.detach().reshape(1)

        gathered_grad_abs = [torch.empty_like(local_grad_abs) for _ in range(world)]
        gathered_grad_indices = [torch.empty_like(local_grad_index) for _ in range(world)]
        gathered_loss_diffs = [torch.empty_like(local_grad_abs) for _ in range(world)]
        gathered_loss_steps = [torch.empty_like(local_loss_step) for _ in range(world)]
        dist.all_gather(gathered_grad_abs, local_grad_abs)
        dist.all_gather(gathered_grad_indices, local_grad_index)
        dist.all_gather(gathered_loss_diffs, local_loss_diff.reshape(1))
        dist.all_gather(gathered_loss_steps, local_loss_step)

        dist.all_reduce(local_loss_diff, op=dist.ReduceOp.MAX)
        dist.all_reduce(output_diff, op=dist.ReduceOp.MAX)
        dist.all_reduce(grad_abs_diff, op=dist.ReduceOp.MAX)
        dist.all_reduce(grad_rel_diff, op=dist.ReduceOp.MAX)
        dist.all_reduce(grad_checked_count, op=dist.ReduceOp.MAX)
        mismatch_count = torch.tensor(len(local_mismatch_names), device=device, dtype=torch.long)
        dist.all_reduce(mismatch_count, op=dist.ReduceOp.SUM)

        if rank == 0:
            grad_names = tuple(sorted(set(reference_grads) | set(candidate_grads)))
            top_grad_rank = max(range(world), key=lambda idx: float(gathered_grad_abs[idx].item()))
            top_grad_index = int(gathered_grad_indices[top_grad_rank].item())
            top_loss_rank = max(range(world), key=lambda idx: float(gathered_loss_diffs[idx].item()))
            top_loss_step = int(gathered_loss_steps[top_loss_rank].item())
            top_grad_name = grad_names[top_grad_index] if 0 <= top_grad_index < len(grad_names) else ""
            row = {
                "reference": args.reference_mode,
                "candidate": args.candidate_mode,
                "world": world,
                "shard": args.shard or world,
                "model": args.model,
                "layers": args.layers,
                "hidden": args.hidden,
                "intermediate": args.intermediate,
                "heads": args.heads,
                "seq": args.seq_len,
                "batch": args.batch_size,
                "dtype": args.dtype,
                "steps": args.steps,
                "distinct_rank_inputs": int(args.distinct_rank_inputs),
                "activation_checkpoint": int(args.activation_checkpoint),
                "deterministic": int(args.deterministic),
                "max_loss_abs_diff": f"{local_loss_diff.item():.9g}",
                "max_loss_step": top_loss_step,
                "max_output_abs_diff": f"{output_diff.item():.9g}",
                "max_grad_abs_diff": f"{grad_abs_diff.item():.9g}",
                "max_grad_rel_diff": f"{grad_rel_diff.item():.9g}",
                "grad_checked_params": int(grad_checked_count.item()),
                "grad_mismatched_params": int(mismatch_count.item()),
                "grad_max_abs_param": top_grad_name,
                "grad_max_abs_rank": top_grad_rank,
            }
            lines = [
                "# EQROW fields: reference candidate world shard model layers hidden intermediate heads seq batch dtype steps distinct_rank_inputs activation_checkpoint deterministic max_loss_abs_diff max_loss_step max_output_abs_diff max_grad_abs_diff max_grad_rel_diff grad_checked_params grad_mismatched_params grad_max_abs_param grad_max_abs_rank",
                _format_eqrow(row),
            ]
            _write_log(args.log, lines, overwrite=args.overwrite_log)
            if args.json:
                os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
                with open(args.json, "w", encoding="utf-8") as json_file:
                    json.dump({"config": asdict(config), "result": row}, json_file, indent=2)
            for line in lines:
                print(line, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
