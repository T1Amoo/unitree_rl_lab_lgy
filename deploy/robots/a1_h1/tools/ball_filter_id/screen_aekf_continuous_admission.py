#!/usr/bin/env python3
"""Continuous offline AEKF admission replay and output-delay sensitivity.

This tool closes two deliberately separate admission gaps without changing the
online ROS/C++ chain or the existing AEKF implementation:

* a position jump does *not* reset the filter, so a new ball inside the same
  receive epoch must pass the normal five-frame causal reacquisition route;
* a declared 0/1/2/5 ms delay is added after the camera message receive time
  before an AEKF posterior can be consumed by an actor tick.

The strict hit-plane label remains offline-only.  All methods retain one row
per recorded actor decision.  Missing output is therefore part of the common
denominator rather than being filtered away.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fit_aekf_shadow import (
    FilterParams,
    Physics,
    TraceData,
    _baseline_prediction_is_plausible,
    _baseline_time_with_reason,
    _dataset_identity,
    _parse_path_list,
    _prepare_output_dir,
    _replay_filter_actor_gate,
    _validate_hit_plane_profiles,
    _validate_split_paths,
    run_track_filter,
)


DEFAULT_OUTPUT_DELAYS_MS = (0.0, 1.0, 2.0, 5.0)
METRIC_WINDOW_S = 0.65
FALSE_YZ_M = 0.15
FALSE_T_S = 0.08


def _delay_name(delay_ms: float) -> str:
    return f"aekf_cont_delay{delay_ms:g}ms".replace(".", "p")


def continuous_epoch_ids(camera: pd.DataFrame, max_gap_s: float) -> pd.Series:
    """Return receive-order epochs without using position jumps as resets.

    A non-positive source-time step is an out-of-order/duplicate packet.  The
    online filter rejects it while retaining its current posterior, so it must
    not create an optimistic reset here.  Only a positive stale gap in source
    time or receive time starts a fresh epoch.  Position discontinuity is
    intentionally absent: it must use the normal five-frame reacquisition.
    """

    source = pd.to_numeric(camera.source_s, errors="coerce")
    receive = pd.to_numeric(camera.recv_s, errors="coerce")
    source_gap = source.diff()
    receive_gap = receive.diff()
    reset = source_gap.gt(max_gap_s) | receive_gap.gt(max_gap_s)
    if len(reset):
        reset.iloc[0] = True
    return reset.cumsum().astype(int)


def delayed_output_states(states: pd.DataFrame, delay_s: float) -> pd.DataFrame:
    """Shift filter-output availability, never its physical source clock."""

    if delay_s < 0.0:
        raise ValueError("output delay must be non-negative")
    shifted = states.copy()
    if shifted.empty:
        return shifted
    shifted["recv_s"] = shifted.recv_s + delay_s
    if "last_accepted_recv_s" in shifted:
        shifted["last_accepted_recv_s"] = shifted.last_accepted_recv_s + delay_s
    return shifted


def _epoch_contract(trace: TraceData, physics: Physics) -> pd.DataFrame:
    camera = (
        trace.camera.copy()
        .sort_values(["recv_s", "seq"], kind="stable")
        .reset_index(drop=True)
    )
    camera["source_gap_from_previous_s"] = camera.source_s.diff()
    camera["recv_gap_from_previous_s"] = camera.recv_s.diff()
    camera["position_jump_from_previous_m"] = np.sqrt(
        camera.x.diff() ** 2 + camera.y.diff() ** 2 + camera.z.diff() ** 2
    )
    camera["continuous_epoch"] = continuous_epoch_ids(
        camera, physics.max_track_gap_s
    )
    return camera


def _truth_epoch(camera: pd.DataFrame, clean_track: int, truth_t: float) -> int:
    """Choose the stale-gap epoch containing the latest causal track sample."""

    causal = camera[
        camera.track.eq(clean_track) & camera.source_s.lt(truth_t)
    ].sort_values(["source_s", "recv_s"], kind="stable")
    if causal.empty:
        raise ValueError(
            f"track {clean_track} has no causal sample before truth_t={truth_t:.9f}"
        )
    return int(causal.continuous_epoch.iloc[-1])


def _baseline_row(gate: pd.Series, trace: TraceData, physics: Physics) -> dict[str, object]:
    valid = _baseline_prediction_is_plausible(
        gate, physics, trace.actor_y_range, trace.actor_z_range
    )
    if valid:
        pred_t, reason_t = _baseline_time_with_reason(gate, physics)
        reason = "valid"
    else:
        pred_t = math.nan
        reason = (
            "baseline_invalid_or_sentinel_prediction"
            if float(gate.gate_engaged) > 0.5
            else f"baseline_{gate.gate_reason}"
        )
        reason_t = reason
    return {
        "method": "current_alpha_beta_mlp",
        "output_delay_ms": math.nan,
        "pred_y": float(gate.gate_pred_y) if valid else math.nan,
        "pred_z": float(gate.gate_pred_z) if valid else math.nan,
        "pred_t": pred_t,
        "failure_reason": reason,
        "failure_reason_t": reason_t,
        "gate_live": float(gate.gate_live),
        "gate_engaged": float(gate.gate_engaged),
        "method_gate_live": float(gate.gate_live),
        "method_gate_engaged": float(gate.gate_engaged),
        "method_gate_reason": str(gate.gate_reason),
        "last_accepted_source_s": math.nan,
        "last_accepted_recv_s": math.nan,
        "last_reacquire_source_s": math.nan,
        "current_ball_posterior": math.nan,
    }


def replay_trace_continuously(
    trace: TraceData,
    params: FilterParams,
    physics: Physics,
    output_delays_ms: list[float],
) -> pd.DataFrame:
    """Replay every strict crossing from a gap-only continuous epoch."""

    camera = _epoch_contract(trace, physics)
    epoch_groups = {
        int(epoch): frame.reset_index(drop=True)
        for epoch, frame in camera.groupby("continuous_epoch", sort=False)
    }
    rows: list[dict[str, object]] = []
    for truth in trace.truth.itertuples(index=False):
        clean_track = int(truth.track)
        epoch = _truth_epoch(camera, clean_track, float(truth.truth_t))
        epoch_group = epoch_groups[epoch]
        clean_group = camera[
            camera.track.eq(clean_track) & camera.continuous_epoch.eq(epoch)
        ].reset_index(drop=True)
        if clean_group.empty:
            raise RuntimeError(
                f"empty clean-track/epoch segment: track={clean_track} epoch={epoch}"
            )
        # This is the source stamp on the first receive-ordered sample at the
        # clean-track boundary, not min(source_s): a later out-of-order packet
        # must not move the attribution boundary backwards.
        clean_source_start = float(clean_group.iloc[0].source_s)
        clean_source_min = float(clean_group.source_s.min())
        clean_recv_start = float(clean_group.recv_s.min())
        epoch_recv_start = float(epoch_group.recv_s.min())
        epoch_recv_end = float(epoch_group.recv_s.max())
        boundary = clean_group.iloc[0]
        boundary_source_gap = float(boundary.source_gap_from_previous_s)
        boundary_recv_gap = float(boundary.recv_gap_from_previous_s)
        boundary_position_jump = float(boundary.position_jump_from_previous_m)
        jump_only_continuation = bool(
            math.isfinite(boundary_position_jump)
            and boundary_position_jump > 0.35
            and math.isfinite(boundary_source_gap)
            and 0.0 < boundary_source_gap <= physics.max_track_gap_s
            and math.isfinite(boundary_recv_gap)
            and 0.0 < boundary_recv_gap <= physics.max_track_gap_s
        )

        states, _, _, _ = run_track_filter(
            epoch_group,
            float(truth.truth_t),
            params,
            physics,
            collect_nll=False,
        )
        full_epoch_gates = trace.gates[
            (trace.gates.decision_time_s >= epoch_recv_start)
            & (trace.gates.decision_time_s <= epoch_recv_end)
            & (trace.gates.decision_time_s < float(truth.truth_t))
        ].drop_duplicates("gate_seq", keep="first")
        delayed_replays: dict[str, dict[int, dict[str, object]]] = {}
        delay_by_method: dict[str, float] = {}
        for delay_ms in output_delays_ms:
            method = _delay_name(delay_ms)
            delay_by_method[method] = float(delay_ms)
            delayed_replays[method] = _replay_filter_actor_gate(
                delayed_output_states(states, delay_ms / 1000.0),
                full_epoch_gates,
                trace,
                method,
                physics,
            )

        # Gate state and AEKF posterior are warmed from the gap-only epoch, but
        # first-availability starts at this ball's clean camera-track boundary.
        output_gates = full_epoch_gates[
            full_epoch_gates.decision_time_s >= clean_recv_start
        ]
        metric_start = max(clean_recv_start, float(truth.truth_t) - METRIC_WINDOW_S)
        for gate_tuple in output_gates.itertuples(index=False):
            gate = pd.Series(gate_tuple._asdict())
            decision_t = float(gate.decision_time_s)
            common: dict[str, object] = {
                "trace": trace.path.name,
                "split": trace.split,
                "track": clean_track,
                "continuous_epoch": epoch,
                "gate_seq": int(gate.gate_seq),
                "decision_t": decision_t,
                "truth_t": float(truth.truth_t),
                "truth_y": float(truth.truth_y),
                "truth_z": float(truth.truth_z),
                "true_horizon_s": float(truth.truth_t) - decision_t,
                "clean_track_recv_start_t": clean_recv_start,
                "clean_track_source_start_t": clean_source_start,
                "clean_track_source_min_t": clean_source_min,
                "continuous_epoch_recv_start_t": epoch_recv_start,
                "clean_track_source_gap_s": boundary_source_gap,
                "clean_track_recv_gap_s": boundary_recv_gap,
                "clean_track_position_jump_m": boundary_position_jump,
                "jump_only_continuation": float(jump_only_continuation),
                "metric_window_start_t": metric_start,
                "in_metric_window": float(decision_t >= metric_start),
                "recorded_gate_live": float(gate.gate_live),
                "recorded_gate_engaged": float(gate.gate_engaged),
                "recorded_gate_reason": str(gate.gate_reason),
            }
            rows.append({**common, **_baseline_row(gate, trace, physics)})
            for method, replay in delayed_replays.items():
                cached = replay.get(int(gate.gate_seq))
                if cached is None:
                    raise RuntimeError(
                        f"missing continuous actor replay: {trace.path.name} "
                        f"track={clean_track} gate={int(gate.gate_seq)} method={method}"
                    )
                last_accepted_source = float(
                    cached.get("last_accepted_source_s", math.nan)
                )
                current_ball = bool(
                    math.isfinite(last_accepted_source)
                    and last_accepted_source >= clean_source_start - 1.0e-6
                )
                rows.append(
                    {
                        **common,
                        **cached,
                        "output_delay_ms": delay_by_method[method],
                        "current_ball_posterior": float(current_ball),
                    }
                )

    ledger = pd.DataFrame(rows)
    if ledger.empty:
        return ledger
    ledger["available_yz"] = np.isfinite(ledger.pred_y) & np.isfinite(ledger.pred_z)
    ledger["available_t"] = np.isfinite(ledger.pred_t)
    ledger["current_ball_available_yz"] = (
        ledger.available_yz & ledger.current_ball_posterior.fillna(0.0).gt(0.5)
    )
    ledger["error_y"] = ledger.pred_y - ledger.truth_y
    ledger["error_z"] = ledger.pred_z - ledger.truth_z
    ledger["error_t"] = ledger.pred_t - ledger.truth_t
    ledger["false_accept_yz"] = ledger.available_yz & (
        ledger.error_y.abs().gt(FALSE_YZ_M) | ledger.error_z.abs().gt(FALSE_YZ_M)
    )
    ledger["false_accept_t"] = ledger.available_t & ledger.error_t.abs().gt(FALSE_T_S)
    assert_equal_denominators(ledger)
    return ledger


def assert_equal_denominators(ledger: pd.DataFrame) -> None:
    """Require every configured method on every recorded decision."""

    if ledger.empty:
        return
    key = ["trace", "track", "gate_seq"]
    expected = set(str(value) for value in ledger.method.unique())
    for decision_key, frame in ledger.groupby(key, sort=False):
        methods = set(str(value) for value in frame.method)
        if methods != expected or frame.method.duplicated().any():
            raise ValueError(
                f"unequal decision denominator at {decision_key}: "
                f"expected={sorted(expected)} got={sorted(methods)}"
            )


def _distribution(values: list[float]) -> dict[str, float | int]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    return {
        "n": int(len(finite)),
        "median": float(np.median(finite)) if len(finite) else math.nan,
        "p95": float(np.quantile(finite, 0.95)) if len(finite) else math.nan,
    }


def _first_latency(
    method_frame: pd.DataFrame, available_column: str
) -> dict[str, float | int]:
    latencies: list[float] = []
    events = 0
    censored = 0
    for _, track in method_frame.groupby(["trace", "track"], sort=False):
        events += 1
        track = track.sort_values("decision_t")
        available = track[track[available_column]]
        if available.empty:
            censored += 1
            continue
        start_t = float(track.clean_track_recv_start_t.iloc[0])
        latencies.append(1000.0 * (float(available.decision_t.iloc[0]) - start_t))
    return {
        "events": events,
        "captured": len(latencies),
        "censored": censored,
        **{f"latency_ms_{key}": value for key, value in _distribution(latencies).items()},
    }


def _error_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    result: dict[str, float | int] = {"decisions": int(len(frame))}
    for name, available, error in (
        ("y", frame.available_yz, frame.error_y),
        ("z", frame.available_yz, frame.error_z),
        ("t", frame.available_t, frame.error_t),
    ):
        values = np.abs(pd.to_numeric(error[available], errors="coerce").to_numpy(float))
        values = values[np.isfinite(values)]
        result[f"{name}_n"] = int(len(values))
        result[f"{name}_mae"] = float(np.mean(values)) if len(values) else math.nan
        result[f"{name}_p95"] = float(np.quantile(values, 0.95)) if len(values) else math.nan
    return result


def summarize_admission(ledger: pd.DataFrame) -> dict[str, object]:
    """Summarize equal-denominator availability and conditional errors."""

    assert_equal_denominators(ledger)
    report: dict[str, object] = {
        "schema": "a1_aekf_continuous_admission_v1",
        "denominator_contract": (
            "one row per method per recorded actor decision from this ball's clean "
            "camera-track receive start to strict crossing; unavailable output remains "
            "in the denominator"
        ),
        "first_actor_available_semantics": (
            "first finite actor-gated y/z after clean-track receive start; it may still "
            "be a coasted previous-ball output and must be read with false_accept"
        ),
        "first_current_ball_available_semantics": (
            "AEKF-only: first finite actor-gated y/z whose last accepted measurement "
            "source belongs to the current clean camera track"
        ),
        "error_contract": (
            "MAE/P95 are conditional on finite actor output in the fixed 0.65 s metric "
            "window; coverage and false_accept_per_decision use all equal-denominator ticks"
        ),
        "splits": {},
    }
    for split, split_frame in ledger.groupby("split", sort=False):
        methods: dict[str, object] = {}
        for method, frame in split_frame.groupby("method", sort=False):
            metric = frame[frame.in_metric_window.gt(0.5)]
            jump_only = frame[frame.jump_only_continuation.gt(0.5)]
            is_aekf = str(method).startswith("aekf_cont_delay")
            methods[str(method)] = {
                "full_window_decisions": int(len(frame)),
                "metric_window_decisions": int(len(metric)),
                "coverage_yz_full": float(frame.available_yz.mean()),
                "coverage_t_full": float(frame.available_t.mean()),
                "coverage_yz_metric": float(metric.available_yz.mean()) if len(metric) else 0.0,
                "coverage_t_metric": float(metric.available_t.mean()) if len(metric) else 0.0,
                "false_accept_yz_per_full_decision": float(frame.false_accept_yz.mean()),
                "false_accept_t_per_full_decision": float(frame.false_accept_t.mean()),
                "first_actor_available_yz": _first_latency(frame, "available_yz"),
                "first_current_ball_available_yz": (
                    _first_latency(frame, "current_ball_available_yz")
                    if is_aekf
                    else {
                        "events": int(frame[["trace", "track"]].drop_duplicates().shape[0]),
                        "captured": 0,
                        "censored": int(frame[["trace", "track"]].drop_duplicates().shape[0]),
                        "not_observable_for_recorded_baseline": True,
                    }
                ),
                "metric_errors": _error_metrics(metric),
                "jump_only_continuations": {
                    "events": int(
                        jump_only[["trace", "track"]].drop_duplicates().shape[0]
                    ),
                    "decisions": int(len(jump_only)),
                    "coverage_yz_full": (
                        float(jump_only.available_yz.mean()) if len(jump_only) else math.nan
                    ),
                    "first_actor_available_yz": _first_latency(
                        jump_only, "available_yz"
                    ),
                    "first_current_ball_available_yz": (
                        _first_latency(jump_only, "current_ball_available_yz")
                        if is_aekf
                        else {
                            "events": int(
                                jump_only[["trace", "track"]]
                                .drop_duplicates()
                                .shape[0]
                            ),
                            "captured": 0,
                            "censored": int(
                                jump_only[["trace", "track"]]
                                .drop_duplicates()
                                .shape[0]
                            ),
                            "not_observable_for_recorded_baseline": True,
                        }
                    ),
                },
            }
        report["splits"][str(split)] = {"methods": methods}
    return report


def _source_identity(path: Path) -> dict[str, object]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def _atomic_staging_dir(output_dir: Path) -> Path:
    """Create a unique sibling staging directory; final rename is atomic."""

    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    staging = output_dir.with_name(f".{output_dir.name}.tmp-{uuid.uuid4().hex}")
    _prepare_output_dir(staging)
    return staging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--validation", type=Path, action="append", default=[])
    parser.add_argument("--test", type=Path, action="append", default=[])
    parser.add_argument("--stress", type=Path, action="append", default=[])
    parser.add_argument("--posthoc", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hit-plane-x", type=float, required=True)
    parser.add_argument("--bounce-ch", type=float, default=0.65)
    parser.add_argument("--bounce-velocity-std", type=float, default=0.0)
    parser.add_argument(
        "--output-delays-ms",
        type=float,
        nargs="+",
        default=list(DEFAULT_OUTPUT_DELAYS_MS),
    )
    args = parser.parse_args()
    if args.bounce_ch <= 0.0:
        raise ValueError("--bounce-ch must be > 0")
    delays = list(dict.fromkeys(float(value) for value in args.output_delays_ms))
    if any(value < 0.0 for value in delays):
        raise ValueError("--output-delays-ms must be non-negative")
    split_paths = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
        "stress": args.stress,
        "posthoc": args.posthoc,
    }
    if not any(split_paths.values()):
        raise ValueError("at least one trace is required")
    _validate_split_paths(split_paths)
    _validate_hit_plane_profiles(split_paths, args.hit_plane_x)
    physics = replace(Physics(), hit_plane_x=args.hit_plane_x, bounce_ch=args.bounce_ch)
    params = FilterParams(bounce_velocity_std=args.bounce_velocity_std)
    traces = [
        *(_parse_path_list(paths, split, physics) for split, paths in split_paths.items())
    ]
    traces = [trace for group in traces for trace in group]

    ledgers = []
    for trace in traces:
        print(f"[continuous replay] {trace.split}: {trace.path.name}", flush=True)
        ledgers.append(replay_trace_continuously(trace, params, physics, delays))
    ledger = pd.concat(ledgers, ignore_index=True)
    summary = summarize_admission(ledger)

    final_output_dir = args.output_dir.expanduser().resolve()
    staging_dir = _atomic_staging_dir(final_output_dir)
    ledger.to_csv(staging_dir / "continuous_decision_ledger.csv", index=False)
    ledger[ledger.in_metric_window.gt(0.5)].to_csv(
        staging_dir / "metric_window_ledger.csv", index=False
    )
    (staging_dir / "admission_sensitivity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    source_root = Path(__file__).resolve().parent
    manifest = {
        "schema": "a1_aekf_continuous_admission_manifest_v1",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "generator_argv": list(sys.argv),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "purpose": "offline admission sensitivity only; no online/ROS/robot/cloud mutation",
        "physics": asdict(physics),
        "filter_params": asdict(params),
        "output_delays_ms": delays,
        "continuous_epoch_contract": (
            "reset only on a positive source or receive gap > max_track_gap_s; "
            "non-positive source dt stays in the epoch and is rejected by the filter; "
            "position jump never resets and must use normal five-frame reacquisition"
        ),
        "gate_contract": (
            "actor gate warms from continuous gap-only epoch; reported availability "
            "starts at current clean camera-track receive boundary"
        ),
        "delay_contract": (
            "declared delay is added to camera-recorder receive time and last accepted "
            "receive time before actor consumption; physical source time is unchanged"
        ),
        "denominator_contract": summary["denominator_contract"],
        "known_limitation": (
            "recorder camera receive time is a proxy for future AEKF input arrival; "
            "the explicit delay sweep bounds additional compute/DDS latency"
        ),
        "sources": [
            _source_identity(Path(__file__)),
            _source_identity(source_root / "fit_aekf_shadow.py"),
            _source_identity(source_root / "aekf_gate_replay.py"),
            _source_identity(
                source_root.parent.parent / "src" / "a1_policy_bridge_cpp.cpp"
            ),
        ],
        "datasets": [
            {
                **_dataset_identity(trace.path),
                "split": trace.split,
                "strict_crossings": len(trace.truth),
                "hit_plane_x": physics.hit_plane_x,
                "actor_y_range": list(trace.actor_y_range),
                "actor_z_range": list(trace.actor_z_range),
            }
            for trace in traces
        ],
    }
    (staging_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if final_output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {final_output_dir}")
    staging_dir.rename(final_output_dir)
    print(f"[done] {final_output_dir}", flush=True)


if __name__ == "__main__":
    main()
