#!/usr/bin/env python3
"""Bounded one-factor A/B for causal AEKF phase-Q and far-depth R.

This is an offline shadow tool.  It never imports ROS, controls the robot, or
touches cloud training.  Every candidate is evaluated on the same gate ticks;
the output directory is append-by-new-run and is never overwritten.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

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


def _unique(values: list[float]) -> list[float]:
    output: list[float] = []
    for value in values:
        if value <= 0.0:
            raise ValueError("all A/B scales must be > 0")
        if value not in output:
            output.append(value)
    return output


def _unique_nonnegative(values: list[float]) -> list[float]:
    output: list[float] = []
    for value in values:
        if value < 0.0:
            raise ValueError("bounce velocity std values must be >= 0")
        if value not in output:
            output.append(value)
    return output


def _candidate_name(q_scale: float, r_scale: float, bounce_std: float) -> str:
    return (
        f"aekf_qpost{q_scale:g}_rfar{r_scale:g}_bstd{bounce_std:g}"
        .replace(".", "p")
    )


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
        "--post-event-q-vel-scales",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 1.0, 2.0],
    )
    parser.add_argument(
        "--far-r-cov-scales", type=float, nargs="+", default=[1.0]
    )
    parser.add_argument(
        "--bounce-velocity-stds", type=float, nargs="+", default=[0.8]
    )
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
    _validate_split_paths(split_paths)
    _validate_hit_plane_profiles(split_paths, args.hit_plane_x)
    physics = replace(Physics(), hit_plane_x=args.hit_plane_x)
    traces = [
        *_parse_path_list(args.train, "train", physics),
        *_parse_path_list(args.validation, "validation", physics),
        *_parse_path_list(args.test, "test", physics),
        *_parse_path_list(args.stress, "stress", physics),
        *_parse_path_list(args.final_holdout, "final_holdout", physics),
    ]

    q_scales = _unique(args.post_event_q_vel_scales)
    r_scales = _unique(args.far_r_cov_scales)
    bounce_stds = _unique_nonnegative(args.bounce_velocity_stds)
    base = FilterParams()
    candidates: dict[str, FilterParams] = {}
    for q_scale in q_scales:
        for r_scale in r_scales:
            for bounce_std in bounce_stds:
                name = _candidate_name(q_scale, r_scale, bounce_std)
                candidates[name] = replace(
                    base,
                    post_event_q_vel_scale=q_scale,
                    far_r_cov_scale=r_scale,
                    bounce_velocity_std=bounce_std,
                )

    parts = []
    for trace in traces:
        print(f"[eval] {trace.split}: {trace.path.name}", flush=True)
        parts.append(evaluate_trace_decisions(trace, candidates, physics))
    thresholds = DiagnosticThresholds()
    decisions = annotate_decision_ledger(pd.concat(parts, ignore_index=True), thresholds)
    engaged = decisions[decisions.gate_engaged.gt(0.5)].copy()
    predictions = bucket_decision_ledger(engaged)
    engaged_diagnostics = summarize_decision_diagnostics(engaged, thresholds)
    availability_diagnostics = summarize_decision_diagnostics(decisions, thresholds)
    metrics = summarize_metrics(predictions)

    _prepare_output_dir(args.output_dir)
    decisions.to_csv(args.output_dir / "decision_diagnostics.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    for filename, value in (
        ("diagnostics.json", engaged_diagnostics),
        ("availability_diagnostics.json", availability_diagnostics),
        ("metrics.json", metrics),
    ):
        (args.output_dir / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "schema": "a1_aekf_phase_ab_v3",
        "purpose": "offline one-factor screen; no online/cloud/robot mutation",
        "physics": asdict(physics),
        "candidates": {name: asdict(value) for name, value in candidates.items()},
        "adaptive_noise_contract": {
            "post_event_q_vel_scale": "q_vel multiplier for 100 ms after model bounce or causal reacquire",
            "far_r_cov_scale": "coarse all-axis measurement covariance multiplier beyond 1.25 m camera depth",
            "bounce_velocity_std": "extra z-velocity covariance injected at model bounce",
        },
        "selection_contract": (
            "train diagnoses; validation freezes the direction; test/stress are historical "
            "secondary checks; final_holdout is single-use admission data; no candidate enters "
            "online code unless every admission gate passes"
        ),
        "actor_gate_replay_contract": (
            "baseline uses recorded gate; each AEKF method replays the deployed C++ gate "
            "from clean camera-track start before the 0.65 s metric crop; raw_filter_* "
            "retains pre-gate projection"
        ),
        "datasets": [
            {
                **_dataset_identity(trace.path),
                "split": trace.split,
                "camera_frames": len(trace.camera),
                "strict_crossings": len(trace.truth),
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
