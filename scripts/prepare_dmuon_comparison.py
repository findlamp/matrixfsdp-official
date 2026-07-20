from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Any, Iterable


SYSTEM_ORDER = ("matrixfsdp", "dmuon_matched", "dmuon_native")
PINNED_DMUON_COMMIT = "4293e0e02501937e5b153f7daa018c790646047c"
SYSTEM_LABEL = {
    "matrixfsdp": r"MatrixFSDP",
    "dmuon_matched": r"DMuon-matched",
    "dmuon_native": r"DMuon-native",
}
EXPECTED_SYSTEM_METADATA = {
    "matrixfsdp": {
        "ns_backend": "torch.optim.Muon/direct",
        "ns_kernel": "torch-direct",
        "ns_coefficients": "torch-default",
        "ns_steps": 2,
        "owner_planner": "role-greedy",
        "communication_path": "block-exact-segment-p2p",
        "process_group_policy": "matrixfsdp-runtime",
    },
    "dmuon_matched": {
        "dmuon_version": "0.2.0",
        "dmuon_commit": PINNED_DMUON_COMMIT,
        "ns_backend": "direct/cublas/torch-coefficients",
        "ns_kernel": "cublas",
        "ns_coefficients": "torch-default",
        "ns_steps": 2,
        "owner_planner": "lpt/optimizer-cost",
        "communication_path": "per-owner-packed-broadcast-reduce",
        "process_group_policy": "isolated",
    },
    "dmuon_native": {
        "dmuon_version": "0.2.0",
        "dmuon_commit": PINNED_DMUON_COMMIT,
        "ns_backend": "gram/cute_sm80",
        "ns_kernel": "cute_sm80",
        "ns_coefficients": "dmuon-native-default",
        "ns_steps": 5,
        "owner_planner": "lpt/optimizer-cost",
        "communication_path": "per-owner-packed-broadcast-reduce",
        "process_group_policy": "isolated",
    },
}
CONFIG_FIELDS = (
    "world_size",
    "shard_span",
    "model",
    "layers",
    "hidden",
    "intermediate",
    "heads",
    "seq_len",
    "batch_size",
    "dtype",
    "model_construction_dtype",
    "activation_checkpoint",
    "reshard_after_forward",
    "param_count",
    "routed_param_count",
    "routed_param_numel",
    "muon_lr",
    "muon_momentum",
    "muon_weight_decay",
    "muon_nesterov",
    "muon_rms_matching",
    "adamw_lr",
    "adamw_betas",
    "adamw_weight_decay",
    "adamw_eps",
    "warmup_steps",
    "measured_steps",
    "matrixfsdp_commit",
    "torch_version",
    "cuda_version",
    "nccl_version",
    "gpu",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the paper's DMuon comparison table from JSONL logs.")
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("paper/dmuon_results.tex"))
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def _read_objects(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sequence = 0
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if not line.startswith("{"):
                    object_start = line.find("{")
                    if object_start < 0:
                        continue
                    line = line[object_start:]
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                row["_sequence"] = sequence
                sequence += 1
                rows.append(row)
    return rows


def _benchmark_rows(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        row
        for row in objects
        if row.get("kind") != "correctness_smoke" and row.get("system") in SYSTEM_ORDER
    ]
    if not rows:
        raise ValueError("No benchmark DMuon rows were found in the supplied logs.")
    return rows


def _select_latest_complete_runs(
    rows: list[dict[str, Any]], repeats: int
) -> dict[tuple[int, str], list[dict[str, Any]]]:
    by_run: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        run_id = str(row.get("run_id", "legacy"))
        by_run[(int(row["nodes"]), str(row["system"]), run_id)].append(row)

    selected: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for (nodes, system, _run_id), candidates in by_run.items():
        by_repeat = {int(row["repeat"]): row for row in candidates}
        if len(by_repeat) < repeats:
            continue
        ordered = [by_repeat[index] for index in sorted(by_repeat)[-repeats:]]
        key = (nodes, system)
        previous = selected.get(key)
        if previous is None or max(row["_sequence"] for row in ordered) > max(
            row["_sequence"] for row in previous
        ):
            selected[key] = ordered

    required = {(nodes, system) for nodes in (1, 8) for system in SYSTEM_ORDER}
    missing = sorted(required - selected.keys())
    if missing:
        raise ValueError(
            "Missing complete three-repeat runs for: "
            + ", ".join(f"{nodes} node/{system}" for nodes, system in missing)
        )
    return selected


def _validate_configs(selected: dict[tuple[int, str], list[dict[str, Any]]]) -> None:
    for nodes in (1, 8):
        reference = selected[(nodes, SYSTEM_ORDER[0])][0]
        missing_reference = [field for field in CONFIG_FIELDS if field not in reference]
        if missing_reference:
            raise ValueError(
                f"MatrixFSDP log at {nodes} nodes is missing required fields: "
                + ", ".join(missing_reference)
            )
        for system in SYSTEM_ORDER:
            for row in selected[(nodes, system)]:
                missing = [field for field in CONFIG_FIELDS if field not in row]
                if missing:
                    raise ValueError(
                        f"{system} log at {nodes} nodes is missing required fields: "
                        + ", ".join(missing)
                    )
                differences = [field for field in CONFIG_FIELDS if row.get(field) != reference.get(field)]
                if differences:
                    details = ", ".join(
                        f"{field}: {reference.get(field)!r} != {row.get(field)!r}" for field in differences
                    )
                    raise ValueError(
                        f"Unfair configuration mismatch at {nodes} nodes for {system}: {details}. "
                        "If 25.8B OOMs, rerun all three systems at the same smaller model."
                    )


def _validate_system_metadata(selected: dict[tuple[int, str], list[dict[str, Any]]]) -> None:
    for (nodes, system), rows in selected.items():
        expected = EXPECTED_SYSTEM_METADATA[system]
        for row in rows:
            mismatches = [
                f"{field}: expected {value!r}, got {row.get(field)!r}"
                for field, value in expected.items()
                if row.get(field) != value
            ]
            if mismatches:
                raise ValueError(
                    f"Non-paper {system} configuration at {nodes} nodes: " + "; ".join(mismatches)
                )


def _summaries(
    selected: dict[tuple[int, str], list[dict[str, Any]]]
) -> dict[tuple[int, str], dict[str, Any]]:
    result: dict[tuple[int, str], dict[str, Any]] = {}
    for key, rows in selected.items():
        result[key] = {
            **rows[0],
            "total_ms_median": statistics.median(float(row["total_ms"]) for row in rows),
            "peak_gb_median": statistics.median(float(row["peak_allocated_gb"]) for row in rows),
        }
    return result


def _validate_correctness(
    objects: list[dict[str, Any]],
    summaries: dict[tuple[int, str], dict[str, Any]],
) -> dict[str, Any]:
    smoke_rows = [
        row
        for row in objects
        if row.get("kind") == "correctness_smoke" and row.get("system") == "dmuon_matched"
    ]
    if not smoke_rows:
        raise ValueError(
            "No DMuon-matched correctness smoke row was found. Run EXP=dmuon_smoke and pass "
            "that log together with the endpoint logs."
        )
    smoke = max(smoke_rows, key=lambda row: int(row["_sequence"]))
    if smoke.get("passed") is not True:
        raise ValueError("The latest DMuon-matched correctness smoke did not pass; refusing to build the table.")
    if smoke.get("dtype") != "float32":
        raise ValueError(f"Correctness smoke must use float32, got {smoke.get('dtype')!r}.")
    expected_commit = str(summaries[(1, "dmuon_matched")].get("dmuon_commit", "unknown"))
    if str(smoke.get("dmuon_commit", "unknown")) != expected_commit:
        raise ValueError(
            "Correctness smoke and endpoint benchmarks use different DMuon commits: "
            f"{smoke.get('dmuon_commit')!r} != {expected_commit!r}."
        )
    return smoke


def _comparison_sentence(nodes: int, summaries: dict[tuple[int, str], dict[str, Any]]) -> str:
    matrix_ms = summaries[(nodes, "matrixfsdp")]["total_ms_median"]
    matched_ms = summaries[(nodes, "dmuon_matched")]["total_ms_median"]
    relative_gap = abs(matrix_ms - matched_ms) / min(matrix_ms, matched_ms)
    endpoint = "one node" if nodes == 1 else "eight nodes"
    if relative_gap < 0.05:
        return f"At {endpoint}, MatrixFSDP and DMuon-matched are within 5\\% in total step time."
    if matrix_ms < matched_ms:
        ratio = matched_ms / matrix_ms
        return f"At {endpoint}, MatrixFSDP is ${ratio:.2f}\\times$ faster than DMuon-matched."
    ratio = matrix_ms / matched_ms
    return f"At {endpoint}, DMuon-matched is ${ratio:.2f}\\times$ faster than MatrixFSDP."


def _native_sentence(nodes: int, summaries: dict[tuple[int, str], dict[str, Any]]) -> str:
    matched_ms = summaries[(nodes, "dmuon_matched")]["total_ms_median"]
    native_ms = summaries[(nodes, "dmuon_native")]["total_ms_median"]
    endpoint = "one node" if nodes == 1 else "eight nodes"
    relative_gap = abs(native_ms - matched_ms) / min(native_ms, matched_ms)
    if relative_gap < 0.05:
        return f"DMuon-native and DMuon-matched are within 5\\% at {endpoint}."
    if native_ms < matched_ms:
        ratio = matched_ms / native_ms
        return f"DMuon-native is ${ratio:.2f}\\times$ faster than DMuon-matched at {endpoint}."
    ratio = native_ms / matched_ms
    return f"DMuon-matched is ${ratio:.2f}\\times$ faster than DMuon-native at {endpoint}."


def _format_model(param_count: int) -> str:
    return f"{param_count / 1e9:.1f}B"


def _latex(
    summaries: dict[tuple[int, str], dict[str, Any]],
    smoke: dict[str, Any],
) -> str:
    one = summaries[(1, "matrixfsdp")]
    eight = summaries[(8, "matrixfsdp")]
    dmuon = summaries[(1, "dmuon_matched")]
    commit = str(dmuon.get("dmuon_commit", "unknown"))[:8]
    version = str(dmuon.get("dmuon_version", "unknown"))
    native_backend = str(summaries[(1, "dmuon_native")].get("ns_backend", "Gram NS"))

    lines = [
        r"\subsection{Comparison with concurrent DMuon}\label{sec:eval-dmuon}",
        (
            r"We compare with concurrent DMuon~\cite{dmuon} in separate processes because it patches "
            r"FSDP2 globally. DMuon-matched uses MatrixFSDP's direct Newton--Schulz configuration; "
            r"DMuon-native uses its official Gram backend. Values are medians of three repetitions "
            r"with five warmup and 20 measured steps, using max-rank time and peak allocation."
        ),
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{7pt}",
        r"\caption{Concurrent-work comparison on actual topologies (bf16, sequence 4096, batch 1, "
        r"activation checkpointing, full post-forward reshard, identical routing). DMuon is version "
        + version
        + r" at commit \texttt{"
        + commit
        + r"}; its native backend resolves to \texttt{"
        + native_backend.replace("_", r"\_")
        + r"}.}",
        r"\label{tab:dmuon}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{1 node / 8 GPUs / "
        + _format_model(int(one["param_count"]))
        + r"} & \multicolumn{2}{c}{8 nodes / 64 GPUs / "
        + _format_model(int(eight["param_count"]))
        + r"} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"system & total (ms) & GB/rank & total (ms) & GB/rank \\",
        r"\midrule",
    ]
    for system in SYSTEM_ORDER:
        one_result = summaries[(1, system)]
        eight_result = summaries[(8, system)]
        lines.append(
            f"{SYSTEM_LABEL[system]} & {one_result['total_ms_median']:.0f} & "
            f"{one_result['peak_gb_median']:.1f} & {eight_result['total_ms_median']:.0f} & "
            f"{eight_result['peak_gb_median']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            _comparison_sentence(1, summaries) + " " + _comparison_sentence(8, summaries),
            _native_sentence(1, summaries) + " " + _native_sentence(8, summaries),
            (
                r"The native/matched gap reflects the configured optimizer backend (Gram/"
                r"\texttt{cute\_sm80} versus direct/cuBLAS), not a change in owner communication. "
                r"A separate fp32 smoke test matches the one-step MatrixFSDP update "
                + f"within atol ${float(smoke['atol']):.1e}$ and rtol ${float(smoke['rtol']):.1e}$."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = _parse_args()
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive.")
    objects = _read_objects(args.logs)
    rows = _benchmark_rows(objects)
    selected = _select_latest_complete_runs(rows, args.repeats)
    _validate_configs(selected)
    _validate_system_metadata(selected)
    summaries = _summaries(selected)
    smoke = _validate_correctness(objects, summaries)
    output = _latex(summaries, smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
