#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "test" / "fsdp" / "bench_fsdp2_compare.py"
DEFAULT_MATRIX_MODE = "matrix_owner_muon_role_greedy_custom_collective"
DEFAULT_PATHS = ("native_sendrecv", "grouped_sendrecv", "topology_hierarchical")
CUSTOM_ENV_KEYS = (
    "MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL",
    "MATRIX_FSDP_CUSTOM_REDUCE_SCATTERV_IMPL",
    "MATRIX_FSDP_TOPOLOGY_RANK_ISLANDS",
    "MATRIX_FSDP_TOPOLOGY_ISLAND_SIZE",
)


@dataclass(frozen=True)
class CollectiveScenario:
    label: str
    mode: str
    optimizer: str
    env: Mapping[str, str]


@dataclass(frozen=True)
class CollectivePathRun:
    scenario: str
    custom_allgatherv_impl: str
    trial: int
    returncode: int
    phase_row: dict[str, str]
    runtime_row: dict[str, str]
    runtime_event_rows: tuple[dict[str, str], ...]
    command: tuple[str, ...]
    env: dict[str, str]
    output: str


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare MatrixFSDP custom allgatherv paths in isolated benchmark subprocesses. "
            "The default target is the matrix-owner Muon path against FSDP2 Muon."
        )
    )
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", choices=("mlp", "transformer", "transformer_split_qkv"), default="transformer_split_qkv")
    parser.add_argument("--unit", choices=("linear", "block"), default="block")
    parser.add_argument("--block-group-size", type=int, default=1)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=8192)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--optimizer", choices=("sgd", "adamw", "muon"), default="muon")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--matrix-mode", default=DEFAULT_MATRIX_MODE)
    parser.add_argument(
        "--path",
        action="append",
        choices=("native_sendrecv", "grouped_sendrecv", "topology_hierarchical", "native_group_broadcast", "uneven_all_gather"),
        help="MatrixFSDP custom allgatherv implementation to test. Can be passed multiple times.",
    )
    parser.add_argument("--custom-reduce-scatterv-impl", default="native_reduce")
    parser.add_argument("--matrix-workspace-cache-per-key", type=int, default=0)
    parser.add_argument("--topology-rank-islands", default="")
    parser.add_argument("--include-fsdp2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--activation-checkpoint-wrapper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-use-reentrant", action="store_true")
    parser.add_argument("--runtime-summary", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--runtime-events", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--runtime-event-limit", type=int, default=24)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.trials <= 0:
        parser.error("--trials must be positive.")
    if args.activation_checkpoint_wrapper and not args.activation_checkpoint:
        parser.error("--activation-checkpoint-wrapper requires --activation-checkpoint.")
    if args.matrix_mode.startswith("matrix_owner_muon") and args.optimizer != "muon":
        parser.error(f"{args.matrix_mode} requires --optimizer muon.")

    scenarios = _collective_scenarios(args)
    runs: list[CollectivePathRun] = []
    for trial in range(args.trials):
        for scenario in scenarios:
            command = _benchmark_command(args, scenario)
            env = _subprocess_env(scenario)
            if args.dry_run:
                print(_format_command(command, scenario.env))
                continue
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            run = _parse_run(scenario, trial, completed.returncode, completed.stdout, tuple(command))
            runs.append(run)
            print(f"== {scenario.label} trial={trial} rc={completed.returncode} ==")
            print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
            print(_format_run(run))
            print()

    if args.dry_run:
        return 0

    print("== Custom Collective Path Summary ==")
    print(format_path_run_table(runs))
    print()
    print("== Aggregate ==")
    print(format_path_aggregate_table(runs))
    if any(run.runtime_event_rows for run in runs):
        print()
        print("== Runtime Event Hotspots ==")
        print(format_runtime_event_hotspot_table(runs))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as output_file:
            json.dump([_run_asdict(run) for run in runs], output_file, indent=2)
            output_file.write("\n")
    return 1 if any(run.returncode != 0 for run in runs) else 0


def _collective_scenarios(args: argparse.Namespace) -> list[CollectiveScenario]:
    scenarios: list[CollectiveScenario] = []
    if args.include_fsdp2:
        scenarios.append(CollectiveScenario(f"fsdp2_{args.optimizer}", "fsdp2", args.optimizer, {}))
    for path in tuple(args.path or DEFAULT_PATHS):
        env = {
            "MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL": path,
            "MATRIX_FSDP_CUSTOM_REDUCE_SCATTERV_IMPL": args.custom_reduce_scatterv_impl,
        }
        if path == "topology_hierarchical":
            topology = args.topology_rank_islands or _default_topology_rank_islands(args.world_size)
            if topology:
                env["MATRIX_FSDP_TOPOLOGY_RANK_ISLANDS"] = topology
        scenarios.append(CollectiveScenario(path, args.matrix_mode, args.optimizer, env))
    return scenarios


def _benchmark_command(args: argparse.Namespace, scenario: CollectiveScenario) -> list[str]:
    command = [
        args.python_bin,
        str(BENCH_SCRIPT),
        "--world-size",
        str(args.world_size),
        "--device",
        args.device,
        "--model",
        args.model,
        "--unit",
        args.unit,
        "--block-group-size",
        str(args.block_group_size),
        "--layers",
        str(args.layers),
        "--hidden",
        str(args.hidden),
        "--intermediate",
        str(args.intermediate),
        "--seq-len",
        str(args.seq_len),
        "--heads",
        str(args.heads),
        "--batch-size",
        str(args.batch_size),
        "--optimizer",
        scenario.optimizer,
        "--dtype",
        args.dtype,
        "--warmup-steps",
        str(args.warmup_steps),
        "--steps",
        str(args.steps),
        "--matrix-max-cached-elastic-workspaces-per-key",
        str(args.matrix_workspace_cache_per_key),
        "--mode",
        scenario.mode,
        "--phase-timing",
    ]
    if args.activation_checkpoint:
        command.append("--activation-checkpoint")
    if args.activation_checkpoint_wrapper:
        command.append("--activation-checkpoint-wrapper")
    if args.checkpoint_use_reentrant:
        command.append("--checkpoint-use-reentrant")
    if args.runtime_summary:
        command.append("--runtime-summary")
    if args.runtime_events:
        command.extend(("--runtime-events", "--runtime-event-limit", str(args.runtime_event_limit)))
    return command


def _subprocess_env(scenario: CollectiveScenario) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    for key in CUSTOM_ENV_KEYS:
        env.pop(key, None)
    env.update(scenario.env)
    return env


def _parse_run(
    scenario: CollectiveScenario,
    trial: int,
    returncode: int,
    output: str,
    command: tuple[str, ...],
) -> CollectivePathRun:
    phase_rows, runtime_rows, runtime_event_rows = _parse_tables(output)
    phase_row = _last_row_for_mode(phase_rows, scenario.mode)
    runtime_row = _last_row_for_mode(runtime_rows, scenario.mode)
    return CollectivePathRun(
        scenario=scenario.label,
        custom_allgatherv_impl=scenario.env.get("MATRIX_FSDP_CUSTOM_ALLGATHERV_IMPL", ""),
        trial=trial,
        returncode=returncode,
        phase_row=phase_row,
        runtime_row=runtime_row,
        runtime_event_rows=tuple(_rows_for_mode(runtime_event_rows, scenario.mode)),
        command=command,
        env=dict(scenario.env),
        output=output,
    )


def _parse_tables(output: str) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    headers: list[str] | None = None
    table_kind = ""
    phase_rows: list[dict[str, str]] = []
    runtime_rows: list[dict[str, str]] = []
    runtime_event_rows: list[dict[str, str]] = []
    for line in output.splitlines():
        fields = _split_table_line(line)
        if not fields:
            continue
        if fields[0] == "mode":
            headers = fields
            if "fwd_ms" in fields:
                table_kind = "phase"
            elif "custom_impls" in fields:
                table_kind = "runtime"
            elif "event_group" in fields and "sum_rank_max_ms" in fields:
                table_kind = "runtime_event"
            else:
                table_kind = ""
            continue
        if headers is None or table_kind == "":
            continue
        row = _table_row(headers, fields)
        if row is None:
            continue
        if table_kind == "phase":
            phase_rows.append(row)
        elif table_kind == "runtime":
            runtime_rows.append(row)
        elif table_kind == "runtime_event":
            runtime_event_rows.append(row)
    return phase_rows, runtime_rows, runtime_event_rows


def _last_row_for_mode(rows: Sequence[dict[str, str]], mode: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in rows:
        if row.get("mode") == mode:
            result = row
    return result


def _rows_for_mode(rows: Sequence[dict[str, str]], mode: str) -> list[dict[str, str]]:
    return [row for row in rows if row.get("mode") == mode]


def _split_table_line(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped or set(stripped) <= {"-", " "}:
        return []
    return [field for field in re.split(r"\s{2,}", stripped) if field]


def _table_row(headers: Sequence[str], fields: Sequence[str]) -> dict[str, str] | None:
    if len(fields) == len(headers):
        return dict(zip(headers, fields))
    if len(fields) == len(headers) - 1 and "budget" in headers:
        budget_index = headers.index("budget")
        fixed_fields = list(fields)
        fixed_fields.insert(budget_index, "")
        return dict(zip(headers, fixed_fields))
    return None


def format_path_run_table(runs: Sequence[CollectivePathRun]) -> str:
    headers = (
        "scenario",
        "trial",
        "rc",
        "total_ms",
        "fwd_ms",
        "bwd_ms",
        "step_ms",
        "peak_mem_mb",
        "custom_impls",
        "custom_reduce",
        "owner_peers",
        "owner_bcast_numel",
        "max_owner_chunk",
        "workspace_alloc",
        "workspace_reuse",
        "top_event",
        "top_event_ms",
        "top_event_rank",
    )
    rows = []
    for run in runs:
        top_event = _top_runtime_event(run)
        rows.append(
            (
                run.scenario,
                str(run.trial),
                str(run.returncode),
                run.phase_row.get("total_ms", "n/a"),
                run.phase_row.get("fwd_ms", "n/a"),
                run.phase_row.get("bwd_ms", "n/a"),
                run.phase_row.get("step_ms", "n/a"),
                run.phase_row.get("peak_mem_mb", "n/a"),
                run.runtime_row.get("custom_impls", ""),
                run.runtime_row.get("custom_reduce", ""),
                run.runtime_row.get("owner_peers", ""),
                run.runtime_row.get("owner_bcast_numel", ""),
                run.runtime_row.get("max_owner_chunk", ""),
                run.runtime_row.get("workspace_alloc", ""),
                run.runtime_row.get("workspace_reuse", ""),
                _runtime_event_label(top_event),
                top_event.get("sum_rank_max_ms", "") if top_event else "",
                top_event.get("max_rank", "") if top_event else "",
            )
        )
    return _format_table(headers, rows)


def format_path_aggregate_table(runs: Sequence[CollectivePathRun]) -> str:
    headers = ("scenario", "runs", "p50_total_ms", "mean_total_ms", "p50_fwd_ms", "p50_bwd_ms", "p50_step_ms", "p50_mem_mb", "failures")
    rows = []
    by_scenario: dict[str, list[CollectivePathRun]] = defaultdict(list)
    for run in runs:
        by_scenario[run.scenario].append(run)
    for scenario, scenario_runs in by_scenario.items():
        successful = [run for run in scenario_runs if run.returncode == 0]
        total_values = _float_values(successful, "total_ms")
        rows.append(
            (
                scenario,
                str(len(scenario_runs)),
                _format_stat(statistics.median(total_values) if total_values else None),
                _format_stat(statistics.fmean(total_values) if total_values else None),
                _format_stat(_median_field(successful, "fwd_ms")),
                _format_stat(_median_field(successful, "bwd_ms")),
                _format_stat(_median_field(successful, "step_ms")),
                _format_stat(_median_field(successful, "peak_mem_mb")),
                str(sum(1 for run in scenario_runs if run.returncode != 0)),
            )
        )
    return _format_table(headers, rows)


def format_runtime_event_hotspot_table(
    runs: Sequence[CollectivePathRun],
    *,
    limit: int = 16,
) -> str:
    headers = (
        "scenario",
        "event_group",
        "name",
        "detail",
        "samples",
        "p50_sum_rank_ms",
        "mean_sum_rank_ms",
        "max_sum_rank_ms",
        "worst_rank",
        "p50_max_event_ms",
    )
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for run in runs:
        if run.returncode != 0:
            continue
        for row in run.runtime_event_rows:
            key = (
                run.scenario,
                row.get("event_group", ""),
                row.get("name", ""),
                row.get("detail", ""),
            )
            grouped[key].append(row)

    table_rows = []
    for (scenario, event_group, name, detail), rows in grouped.items():
        sum_values = [_float_or_none(row.get("sum_rank_max_ms")) for row in rows]
        sum_values = [value for value in sum_values if value is not None]
        max_event_values = [_float_or_none(row.get("max_event_ms")) for row in rows]
        max_event_values = [value for value in max_event_values if value is not None]
        if not sum_values:
            continue
        worst_row = max(rows, key=lambda row: _float_or_none(row.get("sum_rank_max_ms")) or float("-inf"))
        table_rows.append(
            (
                scenario,
                event_group,
                name,
                detail,
                str(len(sum_values)),
                _format_stat(statistics.median(sum_values)),
                _format_stat(statistics.fmean(sum_values)),
                _format_stat(max(sum_values)),
                worst_row.get("max_rank", ""),
                _format_stat(statistics.median(max_event_values) if max_event_values else None),
            )
        )

    table_rows.sort(key=lambda row: (-(float(row[6]) if row[6] != "n/a" else -1.0), row[0], row[1], row[2], row[3]))
    return _format_table(headers, table_rows[:limit])


def _float_values(runs: Sequence[CollectivePathRun], field: str) -> list[float]:
    values = []
    for run in runs:
        value = _float_or_none(run.phase_row.get(field))
        if value is not None:
            values.append(value)
    return values


def _median_field(runs: Sequence[CollectivePathRun], field: str) -> float | None:
    values = _float_values(runs, field)
    return statistics.median(values) if values else None


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _format_stat(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _format_run(run: CollectivePathRun) -> str:
    total = run.phase_row.get("total_ms", "n/a")
    fwd = run.phase_row.get("fwd_ms", "n/a")
    bwd = run.phase_row.get("bwd_ms", "n/a")
    mem = run.phase_row.get("peak_mem_mb", "n/a")
    custom = run.runtime_row.get("custom_impls", "")
    top_event = _top_runtime_event(run)
    top_event_text = ""
    if top_event:
        top_event_text = (
            f" top_event={_runtime_event_label(top_event)}"
            f" top_event_ms={top_event.get('sum_rank_max_ms', '')}"
            f" top_event_rank={top_event.get('max_rank', '')}"
        )
    return (
        f"[path] scenario={run.scenario} trial={run.trial} rc={run.returncode} "
        f"total_ms={total} fwd_ms={fwd} bwd_ms={bwd} peak_mem_mb={mem} custom_impls={custom}"
        f"{top_event_text}"
    )


def _top_runtime_event(run: CollectivePathRun) -> dict[str, str]:
    if not run.runtime_event_rows:
        return {}
    return max(
        run.runtime_event_rows,
        key=lambda row: _float_or_none(row.get("sum_rank_max_ms")) or float("-inf"),
    )


def _runtime_event_label(row: Mapping[str, str]) -> str:
    if not row:
        return ""
    event_group = row.get("event_group", "")
    name = row.get("name", "")
    detail = row.get("detail", "")
    label = f"{event_group}:{name}" if event_group else name
    if detail and detail != "-":
        label = f"{label}[{detail}]"
    return label


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    lines = [_format_table_row(headers, widths), _format_table_row(tuple("-" * width for width in widths), widths)]
    lines.extend(_format_table_row(row, widths) for row in rows)
    return "\n".join(lines)


def _format_table_row(values: Sequence[str], widths: Sequence[int]) -> str:
    return "  ".join(value.ljust(width) for value, width in zip(values, widths))


def _default_topology_rank_islands(world_size: int) -> str:
    if world_size <= 1:
        return ""
    midpoint = world_size // 2
    if midpoint == 0 or midpoint == world_size:
        return ""
    return f"0-{midpoint - 1}|{midpoint}-{world_size - 1}"


def _format_command(command: Sequence[str], env: Mapping[str, str]) -> str:
    prefix = " ".join(f"{key}={value}" for key, value in sorted(env.items()))
    return f"{prefix} {' '.join(command)}" if prefix else " ".join(command)


def _run_asdict(run: CollectivePathRun) -> dict[str, object]:
    data = asdict(run)
    data["command"] = list(run.command)
    return data


if __name__ == "__main__":
    raise SystemExit(main())
