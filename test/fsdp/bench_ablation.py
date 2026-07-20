#!/usr/bin/env python3
"""Torchrun-launched MatrixFSDP ablation driver.

Rank 0 appends parseable rows to --log:
  ABLROW   phase timing and peak memory for a case/mode.
  ABLMEM   memory trace rows.
  ABLEVENT runtime event timing rows for the SUT.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from typing import Iterable

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fsdp2_compare as B  # noqa: E402


SUT = "matrix_owner_muon_role_greedy_custom_collective"
MEMORY_CAPPED = "matrix_owner_muon_role_greedy_custom_collective_memory_capped"

CASE_MODES = {
    "owner": (
        SUT,
        "matrix_owner_muon_scope_greedy_custom_collective",
        "matrix_owner_muon_cost_aware_custom_collective",
    ),
    "collective": (
        "matrix_owner_muon_role_greedy",
        "matrix_owner_muon_role_greedy_matrix_all_gather",
        SUT,
    ),
    "lifecycle": (
        "matrix_owner_muon_role_greedy_custom_collective_pre_backward",
        "matrix_owner_muon_role_greedy_custom_collective_post_reshard",
    ),
    "memory": (
        "fsdp2",
        "fsdp2_muon_tuned",
        SUT,
        MEMORY_CAPPED,
    ),
    "runtime": (SUT,),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="MatrixFSDP owner-Muon ablations under torchrun.")
    parser.add_argument("--cases", nargs="+", default=("owner", "collective", "workspace", "lifecycle", "memory", "runtime"))
    parser.add_argument("--workspace-cache-values", default="0,1,2")
    parser.add_argument("--model", default="transformer_split_qkv")
    parser.add_argument("--unit", default="block")
    parser.add_argument("--block-group-size", type=int, default=1)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=16384)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--optimizer", default="muon", choices=("sgd", "adamw", "muon"))
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--workspace-cache", type=int, default=1)
    parser.add_argument("--memory-by-rank", action="store_true")
    parser.add_argument("--runtime-event-limit", type=int, default=32)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--log", default="results/ablation.txt")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")
    mesh = init_device_mesh(args.device, (world,), mesh_dim_names=("dp_shard",))

    if rank == 0:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        if not os.path.exists(args.log):
            with open(args.log, "a", encoding="utf-8") as log_file:
                log_file.write("# MatrixFSDP ablation rows: ABLROW / ABLMEM / ABLEVENT\n")

    cases = _expand_cases(args.cases)
    base_cfg = _make_config(args, world_size=world)
    _write_rank0(args.log, rank, _config_line(args, world))

    if "owner" in cases:
        _run_phase_case("owner", CASE_MODES["owner"], base_cfg, mesh, device, rank, args.log)
    if "collective" in cases:
        _run_phase_case("collective", CASE_MODES["collective"], base_cfg, mesh, device, rank, args.log)
    if "workspace" in cases:
        for cache in _parse_int_list(args.workspace_cache_values):
            cfg = _make_config(args, world_size=world, matrix_max_cached_elastic_workspaces_per_key=cache)
            _run_phase_case(f"workspace_cache_{cache}", (SUT,), cfg, mesh, device, rank, args.log, cache=cache)
    if "lifecycle" in cases:
        _run_phase_case("lifecycle", CASE_MODES["lifecycle"], base_cfg, mesh, device, rank, args.log)
    if "memory" in cases:
        _run_memory_case(
            "memory",
            CASE_MODES["memory"],
            _make_config(args, world_size=world, memory_by_rank=args.memory_by_rank),
            mesh,
            device,
            rank,
            world,
            args.log,
        )
        _run_phase_case("memory_strict", (SUT, MEMORY_CAPPED), base_cfg, mesh, device, rank, args.log)
    if "runtime" in cases:
        runtime_cfg = _make_config(args, world_size=world, matrix_runtime_trace_enabled=True)
        _run_runtime_case("runtime", SUT, runtime_cfg, mesh, device, rank, args.runtime_event_limit, args.log)

    _write_rank0(args.log, rank, f"ABLDONE world={world} cases={','.join(cases)}")
    dist.destroy_process_group()


def _make_config(args: argparse.Namespace, *, world_size: int, **overrides: object) -> B.FSDP2CompareConfig:
    values = dict(
        world_size=world_size,
        device=args.device,
        modes=(),
        unit=args.unit,
        layers=args.layers,
        hidden=args.hidden,
        intermediate=args.intermediate,
        model=args.model,
        seq_len=args.seq_len,
        heads=args.heads,
        block_group_size=args.block_group_size,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        dtype=args.dtype,
        warmup_steps=args.warmup_steps,
        steps=args.steps,
        matrix_max_cached_elastic_workspaces_per_key=args.workspace_cache,
        activation_checkpoint=args.activation_checkpoint,
    )
    values.update(overrides)
    return B.FSDP2CompareConfig(**values)


def _run_phase_case(
    case: str,
    modes: Iterable[str],
    config: B.FSDP2CompareConfig,
    mesh,
    device: torch.device,
    rank: int,
    log: str,
    *,
    cache: int | None = None,
) -> None:
    for mode in modes:
        try:
            row = B._phase_timing_mode(mode, config, mesh, device)
            line = (
                f"ABLROW case={case} mode={mode} cache={cache if cache is not None else config.matrix_max_cached_elastic_workspaces_per_key} "
                f"world={config.world_size} layers={config.layers} hidden={config.hidden} seq={config.seq_len} batch={config.batch_size} "
                f"zero_ms={row.avg_zero_grad_ms:.3f} fwd_ms={row.avg_forward_ms:.3f} bwd_ms={row.avg_backward_ms:.3f} "
                f"step_ms={row.avg_step_ms:.3f} total_ms={row.avg_total_ms:.3f} "
                f"peak_alloc_mb={row.peak_memory_mb:.1f} peak_reserved_mb={row.peak_reserved_mb:.1f} budget={row.prefetch_budget or '-'}"
            )
        except Exception as exc:  # noqa: BLE001
            line = f"ABLROW case={case} mode={mode} ERROR={repr(exc)}"
        _write_rank0(log, rank, line)
        B._cleanup_after_mode(config.device)
        dist.barrier()


def _run_memory_case(
    case: str,
    modes: Iterable[str],
    config: B.FSDP2CompareConfig,
    mesh,
    device: torch.device,
    rank: int,
    world: int,
    log: str,
) -> None:
    for mode in modes:
        try:
            rows = B._memory_trace_mode(mode, config, mesh, device)
            local_rows = [asdict(row) for row in rows]
            gathered: list[list[dict] | None] = [None for _ in range(world)]
            dist.all_gather_object(gathered, local_rows)
            if rank == 0:
                for row in _flatten_memory_rows(gathered):
                    _write_rank0(
                        log,
                        rank,
                        "ABLMEM "
                        f"case={case} mode={mode} rank={row['rank']} phase={row['phase']} "
                        f"current_mb={row['current_memory_mb']:.1f} peak_mb={row['peak_memory_mb']:.1f} "
                        f"reserved_mb={row['current_reserved_mb']:.1f} peak_reserved_mb={row['peak_reserved_mb']:.1f} "
                        f"full_bufs={row['active_full_param_buffers']} full_mb={row['full_param_buffer_mb']:.1f} "
                        f"local_mb={row['local_shard_mb']:.1f} full_grad_mb={row['full_grad_buffer_mb']:.1f} "
                        f"bucket_mb={row['grad_bucket_mb']:.1f} workspace_mb={row['workspace_mb']:.1f} "
                        f"local_grad_mb={row['local_grad_shard_mb']:.1f} opt_state_mb={row['optimizer_state_mb']:.1f} "
                        f"pending_rs={row['pending_backward_reduces']}",
                    )
        except Exception as exc:  # noqa: BLE001
            _write_rank0(log, rank, f"ABLMEM case={case} mode={mode} ERROR={repr(exc)}")
        B._cleanup_after_mode(config.device)
        dist.barrier()


def _run_runtime_case(
    case: str,
    mode: str,
    config: B.FSDP2CompareConfig,
    mesh,
    device: torch.device,
    rank: int,
    limit: int,
    log: str,
) -> None:
    try:
        rows = B._runtime_event_timing_mode(mode, config, mesh, device, limit=limit)
        if rank == 0:
            for row in rows:
                _write_rank0(
                    log,
                    rank,
                    "ABLEVENT "
                    f"case={case} mode={mode} group={row.event_group} name={row.name} detail={row.detail} "
                    f"count={row.count_total} timed={row.timed_total} max_rank={row.max_rank} "
                    f"sum_ms={row.sum_ms_rank_max:.3f} avg_ms={row.avg_ms_rank_max:.3f} max_event_ms={row.max_event_ms:.3f}",
                )
    except Exception as exc:  # noqa: BLE001
        _write_rank0(log, rank, f"ABLEVENT case={case} mode={mode} ERROR={repr(exc)}")
    B._cleanup_after_mode(config.device)
    dist.barrier()


def _flatten_memory_rows(gathered: list[list[dict] | None]) -> list[dict]:
    rows = [row for rank_rows in gathered if rank_rows is not None for row in rank_rows]
    seen = set()
    unique = []
    for row in rows:
        key = (row["mode"], row["rank"], row["phase"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _expand_cases(cases: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(cases)
    if "all" in normalized:
        return ("owner", "collective", "workspace", "lifecycle", "memory", "runtime")
    valid = {"owner", "collective", "workspace", "lifecycle", "memory", "runtime"}
    unknown = sorted(set(normalized) - valid)
    if unknown:
        raise SystemExit(f"unknown cases: {', '.join(unknown)}")
    return normalized


def _parse_int_list(value: str) -> tuple[int, ...]:
    parsed = tuple(int(part) for part in value.replace(" ", ",").split(",") if part)
    if not parsed:
        raise SystemExit("--workspace-cache-values must contain at least one integer")
    return parsed


def _config_line(args: argparse.Namespace, world: int) -> str:
    return (
        "ABLCFG "
        f"world={world} model={args.model} layers={args.layers} hidden={args.hidden} inter={args.intermediate} "
        f"heads={args.heads} seq={args.seq_len} batch={args.batch_size} steps={args.steps} "
        f"warmup={args.warmup_steps} workspace_cache={args.workspace_cache} cases={','.join(_expand_cases(args.cases))}"
    )


def _write_rank0(log: str, rank: int, line: str) -> None:
    if rank != 0:
        return
    print(line, flush=True)
    with open(log, "a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


if __name__ == "__main__":
    main()
