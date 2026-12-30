#!/usr/bin/env python3
"""Causal all-decision diagnostics for the A1 ball-filter shadow replay."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


DECISION_KEY = ["trace", "track", "gate_seq"]
ROW_KEY = [*DECISION_KEY, "method"]


@dataclass(frozen=True)
class DiagnosticThresholds:
    bounce_window_s: float = 0.100
    max_adjacent_tick_s: float = 0.050
    bounce_z_margin_m: float = 0.100
    bounce_vz_min_mps: float = 0.200
    bounce_vx_max_mps: float = -0.500
    min_camera_dt_s: float = 0.005
    max_camera_dt_s: float = 0.075
    false_accept_y_m: float = 0.150
    false_accept_z_m: float = 0.150
    false_accept_t_s: float = 0.080


def _distribution(values: list[float]) -> dict[str, float | int]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    return {
        "n": int(len(finite)),
        "median": float(np.median(finite)) if len(finite) else math.nan,
        "p95": float(np.quantile(finite, 0.95)) if len(finite) else math.nan,
    }


def _first_available(
    method_frame: pd.DataFrame, availability_column: str
) -> dict[str, object]:
    latencies_ms: list[float] = []
    events = 0
    censored = 0
    left_truncated = 0
    total_tracks = 0
    for _, track in method_frame.groupby(["trace", "track"], sort=False):
        track = track.sort_values("decision_t")
        if track.empty:
            continue
        total_tracks += 1
        true_start_t = math.nan
        if "track_recv_start_t" in track:
            true_values = track.track_recv_start_t.dropna().unique()
            if len(true_values) != 1:
                raise ValueError("one track has multiple true receive starts")
            true_start_t = float(true_values[0])
        events += 1
        if "track_window_start_t" in track:
            start_values = track.track_window_start_t.dropna().unique()
            if len(start_values) != 1:
                raise ValueError("one track has multiple availability window starts")
            start_t = float(start_values[0])
        else:
            start_t = float(track.iloc[0].decision_t)
        if math.isfinite(true_start_t):
            if start_t > true_start_t + 1.0e-9:
                # The ledger was cropped after gate warm-up.  Its first row
                # cannot establish the first actor-visible tick from the true
                # camera-track boundary, so do not report a biased latency.
                events -= 1
                left_truncated += 1
                continue
            start_t = true_start_t
        available = track[track[availability_column]]
        if available.empty:
            censored += 1
            continue
        latencies_ms.append(1000.0 * (float(available.iloc[0].decision_t) - start_t))
    return {
        "total_tracks": total_tracks,
        "left_truncated": left_truncated,
        "events": events,
        "captured": len(latencies_ms),
        "censored": censored,
        **{f"latency_ms_{key}": value for key, value in _distribution(latencies_ms).items()},
    }


def _bounce_reacquire(
    method_frame: pd.DataFrame,
    availability_column: str,
    budget_s: float,
) -> dict[str, object]:
    latencies_ms: list[float] = []
    events = 0
    censored = 0
    for _, track in method_frame.groupby(["trace", "track"], sort=False):
        event_values = track.bounce_detect_t.dropna().unique()
        if not len(event_values):
            continue
        if len(event_values) != 1:
            raise ValueError("one track has multiple causal bounce anchors")
        event_t = float(event_values[0])
        candidates = track[
            track.decision_t.between(event_t, event_t + budget_s, inclusive="both")
        ].sort_values("decision_t")
        events += 1
        available = candidates[candidates[availability_column]]
        if available.empty:
            censored += 1
            continue
        latencies_ms.append(1000.0 * (float(available.iloc[0].decision_t) - event_t))
    return {
        "events": events,
        "captured": len(latencies_ms),
        "censored": censored,
        **{f"latency_ms_{key}": value for key, value in _distribution(latencies_ms).items()},
    }


def _paired_bounce_jumps(
    split_frame: pd.DataFrame,
    methods: list[str],
    thresholds: DiagnosticThresholds,
) -> dict[str, dict[str, float | int]]:
    yz_jumps: dict[str, list[float]] = {method: [] for method in methods}
    raw_yz_jumps: dict[str, list[float]] = {method: [] for method in methods}
    t_jumps: dict[str, list[float]] = {method: [] for method in methods}
    for _, track in split_frame.groupby(["trace", "track"], sort=False):
        event_values = track.bounce_detect_t.dropna().unique()
        if not len(event_values):
            continue
        if len(event_values) != 1:
            raise ValueError("one track has multiple causal bounce anchors")
        event_t = float(event_values[0])
        decisions = (
            track[["gate_seq", "decision_t"]]
            .drop_duplicates("gate_seq", keep="first")
            .sort_values("decision_t")
            .reset_index(drop=True)
        )
        for index in range(1, len(decisions)):
            previous = decisions.iloc[index - 1]
            current = decisions.iloc[index]
            # Include the discontinuity from the immediately preceding tick
            # into the first actor output after bounce detection.  Cropping
            # both ticks to the post-detection window would hide exactly that
            # visually important jump.
            if not (
                event_t
                <= float(current.decision_t)
                <= event_t + thresholds.bounce_window_s
            ):
                continue
            if float(current.decision_t - previous.decision_t) > thresholds.max_adjacent_tick_s:
                continue
            previous_rows = track[track.gate_seq.eq(previous.gate_seq)].set_index("method")
            current_rows = track[track.gate_seq.eq(current.gate_seq)].set_index("method")
            paired_yz = all(
                method in previous_rows.index
                and method in current_rows.index
                and bool(previous_rows.loc[method].available_yz)
                and bool(current_rows.loc[method].available_yz)
                for method in methods
            )
            paired_t = all(
                method in previous_rows.index
                and method in current_rows.index
                and bool(previous_rows.loc[method].available_t)
                and bool(current_rows.loc[method].available_t)
                for method in methods
            )
            if not paired_yz and not paired_t:
                continue
            for method in methods:
                before = previous_rows.loc[method]
                after = current_rows.loc[method]
                if paired_yz:
                    yz_jumps[method].append(
                        float(
                            np.hypot(
                                after.pred_y - before.pred_y,
                                after.pred_z - before.pred_z,
                            )
                        )
                    )
                    raw_values = np.asarray(
                        [
                            before.get("raw_pred_y", math.nan),
                            before.get("raw_pred_z", math.nan),
                            after.get("raw_pred_y", math.nan),
                            after.get("raw_pred_z", math.nan),
                        ],
                        dtype=float,
                    )
                    if np.isfinite(raw_values).all():
                        raw_yz_jumps[method].append(
                            float(
                                np.hypot(
                                    after.raw_pred_y - before.raw_pred_y,
                                    after.raw_pred_z - before.raw_pred_z,
                                )
                            )
                        )
                if paired_t:
                    t_jumps[method].append(float(abs(after.pred_t - before.pred_t)))
    report: dict[str, dict[str, float | int]] = {}
    for method in methods:
        report[method] = {
            **{
                f"jump_yz_m_{key}": value
                for key, value in _distribution(yz_jumps[method]).items()
            },
            **{
                f"raw_jump_yz_m_{key}": value
                for key, value in _distribution(raw_yz_jumps[method]).items()
            },
            **{
                f"jump_t_s_{key}": value
                for key, value in _distribution(t_jumps[method]).items()
            },
        }
    return report


def annotate_decision_ledger(
    ledger: pd.DataFrame,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> pd.DataFrame:
    """Add availability/error flags without changing the causal decision set."""

    annotated = ledger.copy()
    annotated["available_yz"] = np.isfinite(annotated.pred_y) & np.isfinite(
        annotated.pred_z
    )
    annotated["available_t"] = np.isfinite(annotated.pred_t)
    annotated["error_y"] = annotated.pred_y - annotated.truth_y
    annotated["error_z"] = annotated.pred_z - annotated.truth_z
    annotated["error_t"] = annotated.pred_t - annotated.truth_t
    annotated["false_accept_yz"] = annotated.available_yz & (
        annotated.error_y.abs().gt(thresholds.false_accept_y_m)
        | annotated.error_z.abs().gt(thresholds.false_accept_z_m)
    )
    annotated["false_accept_t"] = annotated.available_t & annotated.error_t.abs().gt(
        thresholds.false_accept_t_s
    )
    return annotated


def summarize_decision_diagnostics(
    ledger: pd.DataFrame,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> dict[str, object]:
    required = {
        *ROW_KEY,
        "split",
        "decision_t",
        "truth_t",
        "truth_y",
        "truth_z",
        "pred_y",
        "pred_z",
        "pred_t",
        "failure_reason",
        "failure_reason_t",
        "bounce_detect_t",
    }
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise ValueError(f"diagnostic ledger is missing columns: {missing}")
    if ledger.duplicated(ROW_KEY).any():
        raise ValueError("diagnostic ledger row key is not unique")

    ledger = annotate_decision_ledger(ledger, thresholds)

    report: dict[str, object] = {
        "schema": "a1_aekf_decision_diagnostics_v1",
        "thresholds": asdict(thresholds),
        "false_accept_scope": (
            "label-error on strict positive crossings; no certified-negative FPR"
        ),
        "splits": {},
    }
    for split, split_frame in ledger.groupby("split", sort=False):
        methods = sorted(str(method) for method in split_frame.method.unique())
        expected_methods = set(methods)
        complete_keys = {
            tuple(key)
            for key, decision in split_frame.groupby(DECISION_KEY, sort=False)
            if set(str(method) for method in decision.method) == expected_methods
        }
        paired_yz_keys = {
            tuple(key)
            for key, decision in split_frame.groupby(DECISION_KEY, sort=False)
            if tuple(key) in complete_keys and bool(decision.available_yz.all())
        }
        paired_t_keys = {
            tuple(key)
            for key, decision in split_frame.groupby(DECISION_KEY, sort=False)
            if tuple(key) in complete_keys and bool(decision.available_t.all())
        }
        jump_report = _paired_bounce_jumps(split_frame, methods, thresholds)
        method_reports: dict[str, object] = {}
        for method in methods:
            frame = split_frame[split_frame.method.eq(method)].sort_values(
                ["trace", "track", "decision_t"]
            )
            accepted_yz = frame[frame.available_yz]
            accepted_t = frame[frame.available_t]
            paired = frame[
                [
                    tuple(row) in paired_yz_keys
                    for row in frame[DECISION_KEY].itertuples(index=False, name=None)
                ]
            ]
            paired_t = frame[
                [
                    tuple(row) in paired_t_keys
                    for row in frame[DECISION_KEY].itertuples(index=False, name=None)
                ]
            ]
            failure_counts = (
                frame.loc[~frame.available_yz, "failure_reason"]
                .fillna("missing_reason")
                .value_counts()
                .to_dict()
            )
            failure_t_counts = (
                frame.loc[~frame.available_t, "failure_reason_t"]
                .fillna("missing_reason")
                .value_counts()
                .to_dict()
            )
            method_reports[method] = {
                "decisions": int(len(frame)),
                "coverage_yz": float(frame.available_yz.mean()) if len(frame) else 0.0,
                "coverage_t": float(frame.available_t.mean()) if len(frame) else 0.0,
                "coverage_failure_counts": {
                    str(key): int(value) for key, value in failure_counts.items()
                },
                "coverage_t_failure_counts": {
                    str(key): int(value) for key, value in failure_t_counts.items()
                },
                "first_available_yz": _first_available(frame, "available_yz"),
                "first_available_t": _first_available(frame, "available_t"),
                "bounce_reacquire_yz_100ms": _bounce_reacquire(
                    frame, "available_yz", thresholds.bounce_window_s
                ),
                "bounce_reacquire_t_100ms": _bounce_reacquire(
                    frame, "available_t", thresholds.bounce_window_s
                ),
                "false_accept_yz_conditional": (
                    float(accepted_yz.false_accept_yz.mean())
                    if len(accepted_yz)
                    else math.nan
                ),
                "false_accept_yz_per_decision": (
                    float(frame.false_accept_yz.mean()) if len(frame) else math.nan
                ),
                "false_accept_t_conditional": (
                    float(accepted_t.false_accept_t.mean())
                    if len(accepted_t)
                    else math.nan
                ),
                "false_accept_t_per_decision": (
                    float(frame.false_accept_t.mean()) if len(frame) else math.nan
                ),
                "paired_false_accept_yz_n": int(len(paired)),
                "paired_false_accept_yz_rate": (
                    float(paired.false_accept_yz.mean()) if len(paired) else math.nan
                ),
                "paired_false_accept_t_n": int(len(paired_t)),
                "paired_false_accept_t_rate": (
                    float(paired_t.false_accept_t.mean()) if len(paired_t) else math.nan
                ),
                **jump_report[method],
            }
        event_rows = split_frame.drop_duplicates(["trace", "track"], keep="first")
        event_count = int(len(event_rows))
        detected_count = int(event_rows.get("bounce_detected", pd.Series(False)).gt(0.5).sum())
        late_count = int(
            event_rows.get("bounce_detection_late", pd.Series(False)).gt(0.5).sum()
        )
        eligible_count = int(event_rows.bounce_detect_t.notna().sum())
        report["splits"][str(split)] = {
            "complete_decisions": len(complete_keys),
            "paired_yz_decisions": len(paired_yz_keys),
            "paired_t_decisions": len(paired_t_keys),
            "bounce_events": {
                "tracks": event_count,
                "detected": detected_count,
                "late": late_count,
                "eligible": eligible_count,
                "undetected": event_count - detected_count,
            },
            "methods": method_reports,
        }
    return report
