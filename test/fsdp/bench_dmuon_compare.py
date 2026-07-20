from __future__ import annotations

import argparse
import gc
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh


_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bench_fsdp2_compare as B


PINNED_DMUON_COMMIT = "4293e0e02501937e5b153f7daa018c790646047c"
SYSTEMS = ("matrixfsdp", "dmuon_matched", "dmuon_native")
MATRIX_MODE = "matrix_owner_muon_role_greedy_custom_collective"
MUON_LR = 1e-3
MUON_MOMENTUM = 0.5
MUON_WEIGHT_DECAY = 1e-2
ADAMW_LR = 1e-3
ADAMW_BETAS = (0.9, 0.999)
ADAMW_WEIGHT_DECAY = 1e-2
ADAMW_EPS = 1e-8


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated MatrixFSDP/DMuon comparison on real 1- or 8-node topologies."
    )
    parser.add_argument("--system", choices=SYSTEMS, default="matrixfsdp")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--layers", type=int, default=0, help="0 selects 16 layers at 8 GPUs or 128 at 64 GPUs.")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=16384)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", type=Path, default=Path("results/dmuon_compare.jsonl"))
    parser.add_argument("--expected-dmuon-commit", default=PINNED_DMUON_COMMIT)
    parser.add_argument("--allow-unpinned-dmuon", action="store_true")
    parser.add_argument("--native-kernel", default="cute_sm80")
    parser.add_argument("--allow-nonpaper-topology", action="store_true")
    parser.add_argument("--correctness-smoke", action="store_true")
    parser.add_argument("--smoke-atol", type=float, default=5e-4)
    parser.add_argument("--smoke-rtol", type=float, default=5e-4)
    return parser.parse_args()


def _init_distributed() -> tuple[int, int, int, torch.device, DeviceMesh]:
    if not torch.cuda.is_available():
        raise RuntimeError("The DMuon comparison requires CUDA/NCCL.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    mesh = DeviceMesh(
        "cuda",
        torch.arange(world_size),
        mesh_dim_names=("dp_shard",),
    )
    return rank, local_rank, world_size, device, mesh


def _paper_layers(world_size: int) -> int:
    if world_size == 8:
        return 16
    if world_size == 64:
        return 128
    raise ValueError(
        f"No paper endpoint is defined for world_size={world_size}; "
        "pass --layers and --allow-nonpaper-topology for a smoke run."
    )


def _validate_topology(args: argparse.Namespace, world_size: int) -> int:
    if args.nodes <= 0:
        raise ValueError(f"--nodes must be positive, got {args.nodes}.")
    if world_size % args.nodes != 0:
        raise ValueError(f"world_size={world_size} is not divisible by nodes={args.nodes}.")
    if not args.allow_nonpaper_topology:
        expected = {(1, 8), (8, 64)}
        if (args.nodes, world_size) not in expected:
            raise ValueError(
                f"Paper comparison accepts only (nodes, world_size) in {sorted(expected)}, "
                f"got ({args.nodes}, {world_size})."
            )
    layers = args.layers or _paper_layers(world_size)
    if layers <= 0:
        raise ValueError(f"--layers must be positive, got {layers}.")
    return layers


def _config(args: argparse.Namespace, world_size: int, layers: int) -> B.FSDP2CompareConfig:
    return B.FSDP2CompareConfig(
        world_size=world_size,
        device="cuda",
        modes=(MATRIX_MODE,),
        unit="block",
        layers=layers,
        hidden=args.hidden,
        intermediate=args.intermediate,
        heads=args.heads,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        optimizer="muon",
        dtype=args.dtype,
        model="transformer_split_qkv",
        activation_checkpoint=True,
        warmup_steps=args.warmup_steps,
        steps=args.steps,
    )


def _make_model_on_device(
    config: B.FSDP2CompareConfig,
    device: torch.device,
) -> tuple[nn.Module, torch.dtype]:
    """Construct directly on the GPU to avoid a full fp32 CPU staging copy."""
    target_dtype = B._torch_dtype(config)
    construction_dtype = target_dtype
    previous_dtype = torch.get_default_dtype()
    try:
        try:
            torch.set_default_dtype(construction_dtype)
        except (TypeError, RuntimeError):
            if target_dtype != torch.bfloat16:
                raise
            # Older PyTorch releases reject bf16 as the global default because
            # there is no corresponding complex dtype. fp16 has the same bytes.
            construction_dtype = torch.float16
            torch.set_default_dtype(construction_dtype)
        with torch.device(device):
            model = B._make_model(config)
    finally:
        torch.set_default_dtype(previous_dtype)
    if construction_dtype != target_dtype:
        model.to(dtype=target_dtype)
    return model, construction_dtype


def _git_commit(path: Path) -> str | None:
    for candidate in (path, *path.parents):
        if not (candidate / ".git").exists():
            continue
        try:
            return subprocess.check_output(
                ["git", "-C", str(candidate), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return None


def _matrixfsdp_commit() -> str:
    return _git_commit(_THIS_DIR) or "unknown"


def _load_dmuon(args: argparse.Namespace):
    try:
        import dmuon
    except ImportError as exc:
        raise RuntimeError(
            "DMuon is not installed. Check out the pinned commit and install with "
            "`pip install -e \".[syrk]\"` for the A100 native run."
        ) from exc

    try:
        version = importlib.metadata.version("dmuon")
    except importlib.metadata.PackageNotFoundError:
        version = getattr(dmuon, "__version__", "unknown")

    origin = Path(importlib.util.find_spec("dmuon").origin).resolve()
    commit = os.environ.get("DMUON_COMMIT", "").strip() or _git_commit(origin)
    expected = args.expected_dmuon_commit.strip()
    if not args.allow_unpinned_dmuon:
        if not commit:
            raise RuntimeError(
                "Cannot determine the installed DMuon commit. Install it editable from the pinned "
                "checkout or set DMUON_COMMIT explicitly."
            )
        if expected and commit != expected:
            raise RuntimeError(
                f"DMuon commit mismatch: installed {commit}, expected {expected}. "
                "Use the pinned checkout; --allow-unpinned-dmuon is only for diagnostics."
            )
    return dmuon, version, commit or "unknown"


def _torch_direct_coefficients(steps: int) -> list[list[float]]:
    try:
        from torch.optim import _muon as torch_muon
    except ImportError as exc:
        raise RuntimeError("This benchmark requires a PyTorch build with torch.optim.Muon.") from exc
    coefficient = [
        float(torch_muon.DEFAULT_A),
        float(torch_muon.DEFAULT_B),
        float(torch_muon.DEFAULT_C),
    ]
    return [list(coefficient) for _ in range(steps)]


def _prepare_dmuon(
    args: argparse.Namespace,
    model: nn.Module,
    mesh: DeviceMesh,
    config: B.FSDP2CompareConfig,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    dmuon, version, commit = _load_dmuon(args)
    matrix_params = [(name, param) for name, param in model.named_parameters() if param.ndim == 2 and param.numel()]
    routed_param_count = len(matrix_params)
    routed_param_numel = sum(param.numel() for _, param in matrix_params)
    expected_ids = {id(param) for _, param in matrix_params}
    assignment = dmuon.dedicate_params(
        model,
        mesh,
        predicate=lambda _name, param: param.ndim == 2 and param.numel() > 0,
        compute_dtype=B._torch_dtype(config),
        reshard_after_forward=True,
        hook_boundary_predicate=lambda module: B._is_unit(module, config),
        hook_boundary_strict=True,
        owner_strategy="lpt",
        owner_cost_model="optimizer",
        pack_small_params=True,
        process_group_policy="isolated",
    )
    assigned_ids = {id(param) for param in assignment}
    if assigned_ids != expected_ids:
        raise RuntimeError(
            "DMuon routing did not cover exactly the non-empty 2D parameters: "
            f"expected={len(expected_ids)}, assigned={len(assigned_ids)}."
        )
    del assignment, assigned_ids, expected_ids, matrix_params

    # Importing DMuon installs its FSDP2 filter. Dedicated parameters are skipped,
    # while block tails and the root remain on the ordinary FSDP2 path.
    B._apply_fsdp2(model, mesh, config, shard_root=True)

    if args.system == "dmuon_matched":
        ns_steps = 2
        ns = dmuon.NewtonSchulz(
            backend="direct",
            kernel="cublas",
            coefficients=_torch_direct_coefficients(ns_steps),
        )
        resolved_kernel = getattr(getattr(ns, "kernel", None), "value", "unknown")
        ns_label = f"direct/{resolved_kernel}/torch-coefficients"
        ns_coefficients = "torch-default"
    else:
        ns_steps = 5
        ns = dmuon.NewtonSchulz(backend="gram", kernel=args.native_kernel)
        resolved_kernel = getattr(getattr(ns, "kernel", None), "value", "unknown")
        if args.native_kernel != "auto" and resolved_kernel != args.native_kernel:
            raise RuntimeError(
                f"Requested DMuon native kernel {args.native_kernel!r}, resolved {resolved_kernel!r}."
            )
        ns_label = f"gram/{resolved_kernel}"
        ns_coefficients = "dmuon-native-default"

    optimizer = dmuon.Muon(
        model,
        lr=MUON_LR,
        momentum=MUON_MOMENTUM,
        weight_decay=MUON_WEIGHT_DECAY,
        ns_steps=ns_steps,
        adamw_lr=ADAMW_LR,
        adamw_betas=ADAMW_BETAS,
        adamw_weight_decay=ADAMW_WEIGHT_DECAY,
        adamw_eps=ADAMW_EPS,
        ns_backend=ns,
        nesterov=True,
        replicate_async=True,
        group_prepare_ahead=True,
        forward_prefetch_depth=1,
        first_step_progress_log=False,
    )
    metadata = {
        "dmuon_version": version,
        "dmuon_commit": commit,
        "ns_backend": ns_label,
        "ns_kernel": resolved_kernel,
        "ns_coefficients": ns_coefficients,
        "ns_steps": ns_steps,
        "owner_planner": "lpt/optimizer-cost",
        "communication_path": "per-owner-packed-broadcast-reduce",
        "process_group_policy": "isolated",
        "routed_param_count": routed_param_count,
        "routed_param_numel": routed_param_numel,
        "dmuon_backend_status": dmuon.get_backend_status(),
    }
    return model, optimizer, metadata


def _prepare_system(
    args: argparse.Namespace,
    config: B.FSDP2CompareConfig,
    mesh: DeviceMesh,
    device: torch.device,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    torch.manual_seed(args.seed)
    model, construction_dtype = _make_model_on_device(config, device)
    param_count = sum(param.numel() for param in model.parameters())
    matrix_params = [param for param in model.parameters() if param.ndim == 2 and param.numel()]
    if args.system == "matrixfsdp":
        model, optimizer = B._prepare_mode(MATRIX_MODE, model, mesh, config)
        return model, optimizer, {
            "dmuon_version": "n/a",
            "dmuon_commit": "n/a",
            "ns_backend": "torch.optim.Muon/direct",
            "ns_kernel": "torch-direct",
            "ns_coefficients": "torch-default",
            "ns_steps": 2,
            "owner_planner": "role-greedy",
            "communication_path": "block-exact-segment-p2p",
            "process_group_policy": "matrixfsdp-runtime",
            "routed_param_count": len(matrix_params),
            "routed_param_numel": sum(param.numel() for param in matrix_params),
            "dmuon_backend_status": {},
            "param_count": param_count,
            "model_construction_dtype": str(construction_dtype),
        }
    model, optimizer, metadata = _prepare_dmuon(args, model, mesh, config)
    metadata["param_count"] = param_count
    metadata["model_construction_dtype"] = str(construction_dtype)
    return model, optimizer, metadata


def _runtime_versions() -> dict[str, Any]:
    nccl = torch.cuda.nccl.version()
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nccl_version": ".".join(str(part) for part in nccl) if isinstance(nccl, tuple) else str(nccl),
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
    }


def _append_row(path: Path, row: dict[str, Any]) -> None:
    payload = json.dumps(row, sort_keys=True, default=str)
    print(f"DMUONROW {payload}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload + "\n")


def _run_benchmark(
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: torch.device,
    mesh: DeviceMesh,
) -> None:
    layers = _validate_topology(args, world_size)
    if min(args.warmup_steps, args.steps, args.repeats) <= 0:
        raise ValueError("--warmup-steps, --steps, and --repeats must all be positive.")
    config = _config(args, world_size, layers)
    model, optimizer, system_metadata = _prepare_system(args, config, mesh, device)
    param_count = int(system_metadata.pop("param_count"))
    run_id = (
        os.environ.get("DMUON_RUN_ID")
        or os.environ.get("MLP_TASK_ID")
        or os.environ.get("JOB_ID")
        or f"{int(time.time())}-{os.getpid()}"
    )

    torch.manual_seed(args.seed + 1)
    x, target = B._make_inputs(config, device)
    B._run_steps(model, optimizer, x, target, args.warmup_steps, "cuda")

    common = {
        "schema": 1,
        "run_id": run_id,
        "system": args.system,
        "matrixfsdp_commit": _matrixfsdp_commit() if rank == 0 else "",
        "nodes": args.nodes,
        "world_size": world_size,
        "shard_span": world_size,
        "model": config.model,
        "layers": config.layers,
        "hidden": config.hidden,
        "intermediate": config.intermediate,
        "heads": config.heads,
        "seq_len": config.seq_len,
        "batch_size": config.batch_size,
        "dtype": config.dtype,
        "activation_checkpoint": config.activation_checkpoint,
        "reshard_after_forward": True,
        "muon_lr": MUON_LR,
        "muon_momentum": MUON_MOMENTUM,
        "muon_weight_decay": MUON_WEIGHT_DECAY,
        "muon_nesterov": True,
        "muon_rms_matching": True,
        "adamw_lr": ADAMW_LR,
        "adamw_betas": ADAMW_BETAS,
        "adamw_weight_decay": ADAMW_WEIGHT_DECAY,
        "adamw_eps": ADAMW_EPS,
        "param_count": param_count,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.steps,
        **_runtime_versions(),
        **system_metadata,
    }

    for repeat in range(args.repeats):
        dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = B._model_loss(model, x, target)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started

        values = torch.tensor(
            [elapsed, torch.cuda.max_memory_allocated(device)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        if rank == 0:
            _append_row(
                args.log,
                {
                    **common,
                    "repeat": repeat,
                    "total_ms": values[0].item() * 1000.0 / args.steps,
                    "peak_allocated_gb": values[1].item() / (1024.0**3),
                },
            )
    dist.barrier()


def _run_correctness_smoke(
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: torch.device,
    mesh: DeviceMesh,
) -> None:
    if args.system != "dmuon_matched":
        raise ValueError("--correctness-smoke must use --system dmuon_matched.")
    config = B.FSDP2CompareConfig(
        world_size=world_size,
        device="cuda",
        modes=(MATRIX_MODE,),
        unit="block",
        layers=2,
        hidden=128,
        intermediate=512,
        heads=4,
        seq_len=32,
        batch_size=2,
        optimizer="muon",
        dtype="float32",
        model="transformer_split_qkv",
        activation_checkpoint=False,
        steps=1,
    )

    # Run MatrixFSDP before importing DMuon: importing DMuon globally patches
    # FSDP2's managed-parameter filter. The benchmark modes remain isolated in
    # separate jobs; this one-way ordering keeps the small smoke comparison fair.
    torch.manual_seed(args.seed)
    matrix_model, _ = _make_model_on_device(config, device)
    matrix_model, matrix_optimizer = B._prepare_mode(MATRIX_MODE, matrix_model, mesh, config)
    torch.manual_seed(args.seed + 1 + rank)
    x, target = B._make_inputs(config, device)
    matrix_optimizer.zero_grad(set_to_none=True)
    matrix_loss = B._model_loss(matrix_model, x, target)
    matrix_loss.backward()
    matrix_optimizer.step()
    torch.cuda.synchronize(device)

    from matrix_fsdp.checkpoint.state_dict import matrix_state_dict

    matrix_full_state = {
        name: tensor.detach().cpu()
        for name, tensor in matrix_state_dict(matrix_model, full_state=True)["params"].items()
    }
    matrix_loss_value = matrix_loss.detach().clone()
    del matrix_optimizer, matrix_model, matrix_loss
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    dmuon, version, commit = _load_dmuon(args)
    torch.manual_seed(args.seed)
    candidate, _ = _make_model_on_device(config, device)
    candidate, candidate_optimizer, metadata = _prepare_dmuon(args, candidate, mesh, config)

    torch.manual_seed(args.seed + 1 + rank)
    x, target = B._make_inputs(config, device)

    candidate_optimizer.zero_grad(set_to_none=True)
    candidate_loss = B._model_loss(candidate, x, target)
    candidate_loss.backward()
    candidate_optimizer.step()
    torch.cuda.synchronize(device)

    candidate_state = dmuon.get_model_state_dict(candidate, cpu_offload=False, rank0_only=False)
    if candidate_state.keys() != matrix_full_state.keys():
        raise RuntimeError(
            f"State-dict keys differ: candidate-only={candidate_state.keys() - matrix_full_state.keys()}, "
            f"MatrixFSDP-only={matrix_full_state.keys() - candidate_state.keys()}."
        )

    max_abs = torch.zeros((), dtype=torch.float64, device=device)
    max_rel = torch.zeros((), dtype=torch.float64, device=device)
    allclose = torch.ones((), dtype=torch.int32, device=device)
    for name, expected in matrix_full_state.items():
        actual = candidate_state[name].to(device=device, dtype=torch.float32)
        expected_f32 = expected.detach().to(device=device, dtype=torch.float32)
        difference = (actual - expected_f32).abs()
        max_abs = torch.maximum(max_abs, difference.max().double())
        denominator = expected_f32.abs().clamp_min(1e-8)
        max_rel = torch.maximum(max_rel, (difference / denominator).max().double())
        if not torch.allclose(actual, expected_f32, atol=args.smoke_atol, rtol=args.smoke_rtol):
            allclose.zero_()

    loss_diff = (matrix_loss_value - candidate_loss.detach()).abs().double()
    metrics = torch.stack((loss_diff, max_abs, max_rel))
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    dist.all_reduce(allclose, op=dist.ReduceOp.MIN)
    passed = bool(allclose.item())
    row = {
        "schema": 1,
        "kind": "correctness_smoke",
        "system": args.system,
        "world_size": world_size,
        "dtype": "float32",
        "dmuon_version": version,
        "dmuon_commit": commit,
        "ns_backend": metadata["ns_backend"],
        "loss_abs_diff": metrics[0].item(),
        "param_max_abs_diff": metrics[1].item(),
        "param_max_rel_diff": metrics[2].item(),
        "atol": args.smoke_atol,
        "rtol": args.smoke_rtol,
        "passed": passed,
    }
    if rank == 0:
        print(f"CORRECTNESSROW {json.dumps(row, sort_keys=True)}", flush=True)
        if args.log:
            _append_row(args.log, row)
    if not passed:
        raise AssertionError(
            f"DMuon-matched smoke failed: max_abs={metrics[1].item():.3e}, "
            f"max_rel={metrics[2].item():.3e}."
        )
    dist.barrier()


def main() -> None:
    args = _parse_args()
    rank, _local_rank, world_size, device, mesh = _init_distributed()
    try:
        if args.correctness_smoke:
            _run_correctness_smoke(args, rank, world_size, device, mesh)
        else:
            _run_benchmark(args, rank, world_size, device, mesh)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
