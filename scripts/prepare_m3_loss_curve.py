#!/usr/bin/env python3
"""Prepare the M3 real-data loss table for the paper PGFPlots figure."""

from __future__ import annotations

import argparse
from pathlib import Path


def _parse_kv(line: str) -> dict[str, str]:
    row: dict[str, str] = {}
    for token in line.strip().split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        row[key] = value
    return row


def _read_conv_rows(path: Path) -> dict[str, dict[int, tuple[int, float]]]:
    by_mode: dict[str, dict[int, tuple[int, float]]] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("CONVROW"):
                continue
            row = _parse_kv(line)
            mode = row["mode"]
            step = int(row["step"])
            tokens = int(row["tokens"])
            loss = float(row["loss"])
            by_mode.setdefault(mode, {})[step] = (tokens, loss)
    if len(by_mode) != 2:
        raise ValueError(f"expected two modes, found {sorted(by_mode)}")
    return by_mode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default="results/m3_realdata_manualdp_vs_matrix_allreduce_det_10k.txt")
    parser.add_argument("--out", default="paper/figures/m3_loss_curve_late.dat")
    parser.add_argument("--start-step", type=int, default=3000)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()

    by_mode = _read_conv_rows(Path(args.log))
    modes = sorted(by_mode, key=lambda mode: (0 if mode.startswith("matrix") else 1, mode))
    matrix_mode, reference_mode = modes
    matrix = by_mode[matrix_mode]
    reference = by_mode[reference_mode]
    common_steps = sorted(set(matrix) & set(reference))
    if not common_steps:
        raise ValueError("no common steps found")

    diffs = []
    for step in common_steps:
        matrix_tokens, matrix_loss = matrix[step]
        reference_tokens, reference_loss = reference[step]
        if matrix_tokens != reference_tokens:
            raise ValueError(f"token mismatch at step {step}: {matrix_tokens} vs {reference_tokens}")
        diffs.append((step, matrix_loss - reference_loss))

    selected_steps = [
        step
        for step in common_steps
        if step >= args.start_step and (step - args.start_step) % args.stride == 0
    ]
    if common_steps[-1] >= args.start_step and selected_steps[-1] != common_steps[-1]:
        selected_steps.append(common_steps[-1])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write("step tokens_b matrix_loss reference_loss abs_diff\n")
        for step in selected_steps:
            tokens, matrix_loss = matrix[step]
            _, reference_loss = reference[step]
            handle.write(
                f"{step} {tokens / 1_000_000_000:.6f} "
                f"{matrix_loss:.6f} {reference_loss:.6f} {abs(matrix_loss - reference_loss):.12g}\n"
            )

    max_abs_step, max_abs_diff = max(((step, abs(diff)) for step, diff in diffs), key=lambda item: item[1])
    late_diffs = [(step, diff) for step, diff in diffs if step >= args.start_step]
    late_max_step, late_max_abs = max(((step, abs(diff)) for step, diff in late_diffs), key=lambda item: item[1])
    print(f"matrix_mode={matrix_mode}")
    print(f"reference_mode={reference_mode}")
    print(f"common_steps={len(common_steps)} first={common_steps[0]} last={common_steps[-1]}")
    print(f"max_abs_diff={max_abs_diff:.12g} step={max_abs_step}")
    print(f"late_max_abs_diff={late_max_abs:.12g} step={late_max_step}")
    print(f"wrote={out} rows={len(selected_steps)}")


if __name__ == "__main__":
    main()
