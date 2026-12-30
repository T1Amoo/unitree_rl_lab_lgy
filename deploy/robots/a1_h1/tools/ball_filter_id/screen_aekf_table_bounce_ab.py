#!/usr/bin/env python3
"""Offline one-factor A/B for AEKF table-bounce tangential retention.

The truth crossing label and actor gate ledger stay frozen.  Only the physics
used inside each shadow filter/projection candidate changes.  This tool never
imports ROS and never touches camera services, robot control, or cloud jobs.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from dataclasses import asdict, replace
from pathlib import Path
import sys

import pandas as pd

from aekf_diagnostics import (
    DiagnosticThresholds,
    annotate_decision_ledger,
    summarize_decision_diagnostics,
)
from fit_aekf_shadow import (
    FilterParams,
    Physics,
    _parse_path_list,
    _prepare_output_dir,
    _dataset_identity,
    _validate_hit_plane_profiles,
    _validate_split_paths,
    bucket_decision_ledger,
    evaluate_trace_decisions,
    summarize_metrics,
)


def _unique_retention(values: list[float]) -> list[float]:
    output: list[float] = []
    for value in values:
        if not 0.0 < value <= 1.2:
            raise ValueError("table bounce horizontal retention must be in (0, 1.2]")
        if value not in output:
            output.append(value)
    return output


def _name(value: float, bounce_std: float) -> str:
    return f"aekf_table_ch{value:g}_bstd{bounce_std:g}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--validation", type=Path, action="append", default=[])
    parser.add_argument("--test", type=Path, action="append", default=[])
    parser.add_argument("--stress", type=Path, action="append", default=[])
    parser.add_argument("--final-holdout", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hit-plane-x", type=float, default=-1.243)
    parser.add_argument(
        "--table-bounce-horizontal-retentions",
        type=float,
        nargs="+",
        default=[0.65, 0.75, 0.85, 1.0],
    )
    parser.add_argument("--bounce-velocity-std", type=float, default=0.0)
    args = parser.parse_args()

    split_paths = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
        "stress": args.stress,
        "final_holdout": args.final_holdout,
    }
    if not any(split_paths.values()):
        raise ValueError("at least one dataset path is required")
    if args.bounce_velocity_std < 0.0:
        raise ValueError("--bounce-velocity-std must be >= 0")
    _validate_split_paths(split_paths)
    _validate_hit_plane_profiles(split_paths, args.hit_plane_x)

    label_physics = replace(Physics(), hit_plane_x=args.hit_plane_x)
    traces = [
        *_parse_path_list(args.train, "train", label_physics),
        *_parse_path_list(args.validation, "validation", label_physics),
        *_parse_path_list(args.test, "test", label_physics),
        *_parse_path_list(args.stress, "stress", label_physics),
        *_parse_path_list(args.final_holdout, "final_holdout", label_physics),
    ]
    retentions = _unique_retention(args.table_bounce_horizontal_retentions)
    params = FilterParams(bounce_velocity_std=args.bounce_velocity_std)

    parts: list[pd.DataFrame] = []
    for trace in traces:
        print(f"[eval baseline] {trace.split}: {trace.path.name}", flush=True)
        baseline = evaluate_trace_decisions(trace, {}, label_physics)
        parts.append(baseline)
        for retention in retentions:
            method = _name(retention, args.bounce_velocity_std)
            candidate_physics = replace(label_physics, bounce_ch=retention)
            print(f"[eval {method}] {trace.split}: {trace.path.name}", flush=True)
            evaluated = evaluate_trace_decisions(
                trace, {method: params}, candidate_physics
            )
            parts.append(evaluated[evaluated.method.eq(method)].copy())

    thresholds = DiagnosticThresholds()
    decisions = annotate_decision_ledger(pd.concat(parts, ignore_index=True), thresholds)
    engaged = decisions[decisions.gate_engaged.gt(0.5)].copy()
    predictions = bucket_decision_ledger(engaged)
    diagnostics = summarize_decision_diagnostics(engaged, thresholds)
    availability = summarize_decision_diagnostics(decisions, thresholds)
    metrics = summarize_metrics(predictions)

    _prepare_output_dir(args.output_dir)
    decisions.to_csv(args.output_dir / "decision_diagnostics.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    for filename, value in (
        ("diagnostics.json", diagnostics),
        ("availability_diagnostics.json", availability),
        ("metrics.json", metrics),
    ):
        (args.output_dir / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "schema": "a1_aekf_table_bounce_ab_v3",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "generator_argv": list(sys.argv),
        "purpose": "offline one-factor screen; no online/cloud/robot mutation",
        "label_physics": asdict(label_physics),
        "filter_params": asdict(params),
        "candidate_physics": {
            _name(value, args.bounce_velocity_std): asdict(
                replace(label_physics, bounce_ch=value)
            )
            for value in retentions
        },
        "one_factor_contract": (
            "only table bounce horizontal velocity retention changes; drag, vertical "
            "restitution, Q/R, reacquisition, actor clamps and labels remain frozen"
        ),
        "actor_gate_replay_contract": (
            "baseline uses recorded gate; each AEKF method replays the deployed C++ gate "
            "from clean camera-track start before the 0.65 s metric crop; raw_filter_* "
            "retains pre-gate projection"
        ),
        "metric_denominator_contract": (
            "availability uses all recorded decisions; false-accept has per-decision and "
            "conditional ledgers; paired errors use the common available decision subset"
        ),
        "known_admission_caveats": [
            "left-truncated tracks are excluded from first_available",
            "clean camera-track jump resets can be optimistic versus continuous online reacquisition",
            "future filter compute/DDS output delay is not modeled; run 0/1/2/5 ms sensitivity",
        ],
        "runtime_gate_parameters": {
            "confirm_frames": 1,
            "coast_frames": 5,
            "vx_away_mps": -0.50,
            "y_abs_m": 0.35,
            "hit_seen": "fixed false; deployed C++ has no setter",
        },
        "tool_sources": [
            _dataset_identity(Path(__file__).resolve()),
            _dataset_identity(Path(__file__).with_name("fit_aekf_shadow.py").resolve()),
            _dataset_identity(Path(__file__).with_name("aekf_gate_replay.py").resolve()),
            _dataset_identity(
                Path(__file__).parents[2] / "src" / "a1_policy_bridge_cpp.cpp"
            ),
        ],
        "datasets": [
            {
                **_dataset_identity(trace.path),
                "split": trace.split,
                "camera_frames": len(trace.camera),
                "strict_crossings": len(trace.truth),
                "hit_plane_x": label_physics.hit_plane_x,
                "actor_y_range": list(trace.actor_y_range),
                "actor_z_range": list(trace.actor_z_range),
            }
            for trace in traces
        ],
    }
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[done] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
