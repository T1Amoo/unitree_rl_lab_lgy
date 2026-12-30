#!/usr/bin/env python3
"""Offline actor-level screen for the fixed three-mode AEKF bank.

The script compares five frozen candidates on the same causal trace/gate
ledger: the recorded alpha-beta+MLP baseline, fixed ``C_h=0.65``, fixed
``C_h=0.70``, the prior-weighted static mixture (``eta=0``), and the adaptive
static mixture (``eta=0.25``).  It imports no ROS package and has no online,
robot, camera, training, or cloud side effect.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Sequence

import numpy as np
import pandas as pd

from aekf_diagnostics import (
    DiagnosticThresholds,
    annotate_decision_ledger,
    summarize_decision_diagnostics,
)
from aekf_gate_replay import ReplayBallValidityGate, ReplayGateConfig
from aekf_static_mode_bank import (
    ModeProjection,
    StaticTableBounceModeBank,
    moment_match_gaussians,
)
from fit_aekf_shadow import (
    DT0_S,
    FilterParams,
    Physics,
    ReacquireCandidate,
    TraceData,
    _dataset_identity,
    _initial_state,
    _measurement_rdiag,
    _parse_path_list,
    _policy_transition_between,
    _reacquired_covariance,
    _update_reacquire_candidate,
    _validate_hit_plane_profiles,
    _validate_split_paths,
    bucket_decision_ledger,
    evaluate_trace_decisions,
    project_to_hit_plane_with_reason,
    propagate,
    summarize_metrics,
)


RECORDED_BASELINE = "current_alpha_beta_mlp"
FIXED_065 = "aekf_fixed_ch0p65_bstd0"
FIXED_070 = "aekf_fixed_ch0p70_bstd0"
MIXTURE_ETA0 = "aekf_modebank_ch060_065_070_eta0"
ADAPTIVE_ETA025 = "aekf_modebank_ch060_065_070_eta0p25"
MODE_METHODS = (MIXTURE_ETA0, ADAPTIVE_ETA025)


def _mode_physics(label_physics: Physics) -> list[Physics]:
    return [
        replace(label_physics, bounce_ch=float(ch))
        for ch in StaticTableBounceModeBank().mode_ch
    ]


def _usable_track(group: pd.DataFrame, truth_t: float, physics: Physics) -> pd.DataFrame:
    source_age = group.recv_s - group.source_s
    return (
        group[
            group.source_s.lt(truth_t)
            & source_age.ge(physics.min_measurement_source_age_s - 1.0e-6)
            & source_age.le(physics.max_measurement_source_age_s + 1.0e-6)
        ]
        .sort_values("recv_s")
        .reset_index(drop=True)
    )


def _covariance_columns(mode: int, covariance: np.ndarray) -> dict[str, float]:
    return {
        f"m{mode}_p{row}{column}": float(covariance[row, column])
        for row in range(6)
        for column in range(6)
    }


def _state_row(
    *,
    source_s: float,
    recv_s: float,
    last_accepted_source_s: float,
    last_accepted_recv_s: float,
    accepted: bool,
    reacquired: bool,
    innovation_norm: float,
    mahalanobis: Sequence[float],
    innovation_logdet: Sequence[float],
    model_bounced: Sequence[bool],
    states: Sequence[np.ndarray],
    covariances: Sequence[np.ndarray],
    bank: StaticTableBounceModeBank,
    consecutive_rejections: int,
    filter_context: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "source_s": source_s,
        "recv_s": recv_s,
        "last_accepted_source_s": last_accepted_source_s,
        "last_accepted_recv_s": last_accepted_recv_s,
        "accepted": float(accepted),
        "reacquired": float(reacquired),
        "innovation_norm": innovation_norm,
        "consecutive_rejections": consecutive_rejections,
        "filter_context": filter_context,
        "mode_event_any_seen": float(np.any(bank.table_event_seen)),
        "mode_effective_ch": float(bank.weights @ bank.mode_ch),
    }
    for mode, (state, covariance, weight, mahal, logdet, bounced, seen) in enumerate(
        zip(
            states,
            covariances,
            bank.weights,
            mahalanobis,
            innovation_logdet,
            model_bounced,
            bank.table_event_seen,
        )
    ):
        row[f"mode_weight_{mode}"] = float(weight)
        row[f"mode_mahalanobis_{mode}"] = float(mahal)
        row[f"mode_innovation_logdet_{mode}"] = float(logdet)
        row[f"mode_bounced_{mode}"] = float(bounced)
        row[f"mode_event_seen_{mode}"] = float(seen)
        row.update({f"m{mode}_s{axis}": float(state[axis]) for axis in range(6)})
        row.update(_covariance_columns(mode, covariance))
    return row


def run_track_mode_bank(
    group: pd.DataFrame,
    truth_t: float,
    params: FilterParams,
    label_physics: Physics,
    *,
    adaptive: bool,
) -> pd.DataFrame:
    """Run three parallel AEKFs with one shared Euclidean innovation gate."""

    if params.bounce_velocity_std != 0.0:
        raise ValueError("static mode-bank screen requires bounce_velocity_std=0")
    physics_by_mode = _mode_physics(label_physics)
    usable = _usable_track(group, truth_t, label_physics)
    if len(usable) < 3:
        return pd.DataFrame()

    initialized = None
    init_second_index = 1
    center_physics = physics_by_mode[1]
    for second_index in range(1, min(len(usable), 6)):
        candidate = _initial_state(
            usable.iloc[second_index - 1],
            usable.iloc[second_index],
            params,
            center_physics,
        )
        if candidate is not None:
            initialized = candidate
            init_second_index = second_index
            break
    if initialized is None:
        return pd.DataFrame()

    initial_state, initial_covariance = initialized
    states = [initial_state.copy() for _ in physics_by_mode]
    covariances = [initial_covariance.copy() for _ in physics_by_mode]
    bank = StaticTableBounceModeBank()
    reacquire_candidate = ReacquireCandidate()
    second = usable.iloc[init_second_index]
    last_source = float(second.source_s)
    last_accepted_source = last_source
    last_accepted_recv = float(second.recv_s)
    no_evidence = [math.nan] * len(states)
    no_events = [False] * len(states)
    rows = [
        _state_row(
            source_s=last_source,
            recv_s=last_accepted_recv,
            last_accepted_source_s=last_accepted_source,
            last_accepted_recv_s=last_accepted_recv,
            accepted=True,
            reacquired=False,
            innovation_norm=math.nan,
            mahalanobis=no_evidence,
            innovation_logdet=no_evidence,
            model_bounced=no_events,
            states=states,
            covariances=covariances,
            bank=bank,
            consecutive_rejections=0,
            filter_context="initialized",
        )
    ]
    h = np.c_[np.eye(3), np.zeros((3, 3))]
    identity = np.eye(6)
    consecutive_rejections = 0

    for index in range(init_second_index + 1, len(usable)):
        row = usable.iloc[index]
        source_t = float(row.source_s)
        recv_t = float(row.recv_s)
        dt = source_t - last_source
        if dt <= 0.0:
            continue
        if dt > label_physics.max_track_gap_s:
            break

        predicted_states: list[np.ndarray] = []
        predicted_covariances: list[np.ndarray] = []
        model_bounced: list[bool] = []
        ratio = max(dt / DT0_S, 1.0e-3)
        q_cov = np.diag(
            [params.q_pos_base * ratio**2] * 3
            + [params.q_vel_base * ratio] * 3
        )
        for state, covariance, physics in zip(states, covariances, physics_by_mode):
            predicted, transition, bounced = propagate(state, dt, physics)
            predicted_covariance = transition @ covariance @ transition.T + q_cov
            if bounced:
                predicted_covariance[3, 3] += 0.04
                predicted_covariance[4, 4] += 0.04
                # Frozen contract: no extra z-velocity covariance (bstd=0).
            if not np.isfinite(predicted).all() or not np.isfinite(predicted_covariance).all():
                return pd.DataFrame()
            predicted_states.append(predicted)
            predicted_covariances.append(predicted_covariance)
            model_bounced.append(bool(bounced))

        measurement = row[["x", "y", "z"]].to_numpy(float)
        r_cov = np.diag(_measurement_rdiag(params, float(measurement[0])))
        mahalanobis: list[float] = []
        innovation_logdet: list[float] = []
        innovations: list[np.ndarray] = []
        innovation_covariances: list[np.ndarray] = []
        for predicted, predicted_covariance in zip(
            predicted_states, predicted_covariances
        ):
            innovation = measurement - h @ predicted
            innovation_covariance = h @ predicted_covariance @ h.T + r_cov
            sign, logdet = np.linalg.slogdet(innovation_covariance)
            if sign <= 0.0 or not math.isfinite(float(logdet)):
                return pd.DataFrame()
            mahal = float(
                innovation @ np.linalg.solve(innovation_covariance, innovation)
            )
            if not math.isfinite(mahal):
                return pd.DataFrame()
            innovations.append(innovation)
            innovation_covariances.append(innovation_covariance)
            mahalanobis.append(mahal)
            innovation_logdet.append(float(logdet))

        # One gate for all modes: the Euclidean innovation of the moment-matched
        # predictive mixture, matching the existing AEKF's 12 cm gate unit.
        mixture_state, _ = moment_match_gaussians(
            bank.weights, predicted_states, predicted_covariances
        )
        innovation_norm = float(np.linalg.norm(measurement - mixture_state[:3]))
        accepted = innovation_norm <= params.innovation_limit_m
        reacquired = False
        if accepted:
            updated_states: list[np.ndarray] = []
            updated_covariances: list[np.ndarray] = []
            for predicted, predicted_covariance, innovation, innovation_covariance in zip(
                predicted_states,
                predicted_covariances,
                innovations,
                innovation_covariances,
            ):
                gain = predicted_covariance @ h.T @ np.linalg.inv(innovation_covariance)
                updated_states.append(predicted + gain @ innovation)
                updated_covariances.append(
                    (identity - gain @ h)
                    @ predicted_covariance
                    @ (identity - gain @ h).T
                    + gain @ r_cov @ gain.T
                )
            states = updated_states
            covariances = updated_covariances
            consecutive_rejections = 0
            reacquire_candidate.reset()
            if adaptive:
                bank.update_weights(
                    accepted_by_shared_gate=True,
                    mahalanobis=mahalanobis,
                    innovation_logdet=innovation_logdet,
                    table_event_by_mode=model_bounced,
                )
            else:
                bank.update_weights(
                    accepted_by_shared_gate=False,
                    mahalanobis=mahalanobis,
                    innovation_logdet=innovation_logdet,
                    table_event_by_mode=model_bounced,
                )
        else:
            states = predicted_states
            covariances = predicted_covariances
            consecutive_rejections += 1
            bank.update_weights(
                accepted_by_shared_gate=False,
                mahalanobis=mahalanobis,
                innovation_logdet=innovation_logdet,
                table_event_by_mode=model_bounced,
            )
            candidate_velocity = _update_reacquire_candidate(
                reacquire_candidate,
                measurement,
                source_t,
                params,
                center_physics,
            )
            if candidate_velocity is not None:
                fresh_state = np.r_[measurement, candidate_velocity]
                fresh_covariance = _reacquired_covariance(
                    params, reacquire_candidate
                )
                states = [fresh_state.copy() for _ in physics_by_mode]
                covariances = [fresh_covariance.copy() for _ in physics_by_mode]
                accepted = True
                reacquired = True
                bank.reacquire()
                consecutive_rejections = 0

        if accepted:
            last_accepted_source = source_t
            last_accepted_recv = recv_t
        last_source = source_t
        context = (
            "reacquired_this_frame"
            if reacquired
            else ("accepted" if accepted else "innovation_rejected,reacquire_pending")
        )
        rows.append(
            _state_row(
                source_s=source_t,
                recv_s=recv_t,
                last_accepted_source_s=last_accepted_source,
                last_accepted_recv_s=last_accepted_recv,
                accepted=accepted,
                reacquired=reacquired,
                innovation_norm=innovation_norm,
                mahalanobis=mahalanobis,
                innovation_logdet=innovation_logdet,
                model_bounced=model_bounced,
                states=states,
                covariances=covariances,
                bank=bank,
                consecutive_rejections=consecutive_rejections,
                filter_context=context,
            )
        )
        if reacquired:
            reacquire_candidate.reset()
    return pd.DataFrame(rows)


def _mode_state(row: pd.Series, mode: int) -> np.ndarray:
    return row[[f"m{mode}_s{axis}" for axis in range(6)]].to_numpy(float)


def _mode_covariance(row: pd.Series, mode: int) -> np.ndarray:
    return np.array(
        [
            [float(row[f"m{mode}_p{axis}{column}"]) for column in range(6)]
            for axis in range(6)
        ],
        dtype=np.float64,
    )


def _bank_prediction_at_gate(
    states: pd.DataFrame,
    gate: pd.Series,
    trace: TraceData,
    method: str,
    label_physics: Physics,
) -> dict[str, object]:
    gate_t = float(gate.decision_time_s)
    eligible = states[states.recv_s <= gate_t] if not states.empty else states
    if eligible.empty:
        return {"method": method, "failure_reason": "no_received_posterior", "failure_reason_t": "no_received_posterior"}
    posterior = eligible.iloc[-1]
    last_accepted_recv = float(posterior.last_accepted_recv_s)
    if gate_t - last_accepted_recv > label_physics.max_posterior_recv_age_s:
        return {"method": method, "failure_reason": "stale_posterior", "failure_reason_t": "stale_posterior"}
    state_source_age = gate_t - float(posterior.source_s)
    source_age = gate_t - float(posterior.last_accepted_source_s)
    if state_source_age < -1.0e-6 or source_age < -1.0e-6:
        return {"method": method, "failure_reason": "source_time_after_decision", "failure_reason_t": "source_time_after_decision"}
    if source_age > label_physics.max_source_to_tick_s:
        return {"method": method, "failure_reason": "source_age_exceeded", "failure_reason_t": "source_age_exceeded"}

    weights = np.array([posterior[f"mode_weight_{mode}"] for mode in range(3)], dtype=float)
    physics_by_mode = _mode_physics(label_physics)
    tick_states: list[np.ndarray] = []
    tick_covariances: list[np.ndarray] = []
    projections: list[ModeProjection | None] = []
    projection_reasons: list[str] = []
    for mode, physics in enumerate(physics_by_mode):
        state = _mode_state(posterior, mode)
        covariance = _mode_covariance(posterior, mode)
        tick_state, transition, _ = propagate(
            state, max(state_source_age, 0.0), physics
        )
        tick_covariance = transition @ covariance @ transition.T
        tick_states.append(tick_state)
        tick_covariances.append(tick_covariance)
        projected, reason = project_to_hit_plane_with_reason(
            tick_state, gate_t, physics
        )
        projection_reasons.append(reason)
        projections.append(
            None
            if projected is None
            else ModeProjection(
                state=projected[0],
                # This covariance is used only to retain within/between-mode
                # uncertainty in the ledger; actor outputs use the fused mean.
                covariance=tick_covariance,
                time_s=float(projected[1]),
            )
        )

    tick_state, tick_covariance = moment_match_gaussians(
        weights, tick_states, tick_covariances
    )
    bank = StaticTableBounceModeBank()
    bank.weights = weights.copy()
    fused = bank.project_and_fuse(
        [lambda value=value: value for value in projections]
    )
    diagnostics: dict[str, object] = {
        "method": method,
        "posterior_source_s": float(posterior.source_s),
        "posterior_recv_s": float(posterior.recv_s),
        "state_source_age_s": state_source_age,
        "state_recv_age_s": gate_t - float(posterior.recv_s),
        "last_accepted_source_s": float(posterior.last_accepted_source_s),
        "last_accepted_recv_s": last_accepted_recv,
        "source_age_s": source_age,
        "recv_age_s": gate_t - last_accepted_recv,
        "last_innovation_m": float(posterior.innovation_norm),
        "last_measurement_accepted": float(posterior.accepted),
        "consecutive_rejections": int(posterior.consecutive_rejections),
        "filter_context": str(posterior.filter_context),
        "last_reacquired": float(posterior.reacquired),
        **{f"tick_state_{name}": float(tick_state[index]) for index, name in enumerate(("x", "y", "z", "vx", "vy", "vz"))},
        **{f"mode_weight_{mode}": float(weights[mode]) for mode in range(3)},
        **{f"mode_projection_reason_{mode}": projection_reasons[mode] for mode in range(3)},
        "mode_effective_ch": float(weights @ bank.mode_ch),
        "mode_weight_entropy": float(-np.sum(weights * np.log(np.maximum(weights, 1.0e-300)))),
        "tick_cov_trace": float(np.trace(tick_covariance)),
    }
    if not fused.available or fused.state is None:
        reason = f"modebank_{fused.reason}"
        return {**diagnostics, "failure_reason": reason, "failure_reason_t": reason}

    raw_state = fused.state
    pred_state = raw_state.copy()
    pred_state[1] = np.clip(pred_state[1], *trace.actor_y_range)
    pred_state[2] = np.clip(pred_state[2], *trace.actor_z_range)
    diagnostics.update(
        {
            "raw_pred_y": float(raw_state[1]),
            "raw_pred_z": float(raw_state[2]),
            "pred_y": float(pred_state[1]),
            "pred_z": float(pred_state[2]),
            "pred_t": float(fused.time_s),
            "pred_vx": float(raw_state[3]),
            "pred_vy": float(raw_state[4]),
            "pred_vz": float(raw_state[5]),
            "failure_reason": "valid",
            "failure_reason_t": "valid",
        }
    )
    return diagnostics


def _replay_mode_bank_actor_gate(
    states: pd.DataFrame,
    gates: pd.DataFrame,
    trace: TraceData,
    method: str,
    physics: Physics,
) -> dict[int, dict[str, object]]:
    replay = ReplayBallValidityGate(
        ReplayGateConfig(hit_plane_x=float(physics.hit_plane_x))
    )
    cached: dict[int, dict[str, object]] = {}
    previous_policy_enable: bool | None = None
    previous_gate_t: float | None = None
    ordered = gates.drop_duplicates("gate_seq", keep="first").sort_values(
        ["decision_time_s", "gate_seq"]
    )
    for gate_tuple in ordered.itertuples(index=False):
        gate = pd.Series(gate_tuple._asdict())
        raw = _bank_prediction_at_gate(states, gate, trace, method, physics)
        tick_state = np.array(
            [raw.get(f"tick_state_{name}", math.nan) for name in ("x", "y", "z", "vx", "vy", "vz")],
            dtype=float,
        )
        enabled_value = float(gate.get("policy_enable", math.nan))
        enabled = bool(math.isfinite(enabled_value) and enabled_value > 0.5)
        reset_reason = "none"
        gate_t = float(gate.decision_time_s)
        if previous_gate_t is not None and previous_policy_enable is not None:
            transitioned, event_enabled = _policy_transition_between(
                trace.policies, previous_gate_t, gate_t, previous_policy_enable
            )
            if transitioned:
                replay.reset()
                reset_reason = "policy_event_between_gate_ticks"
            previous_policy_enable = event_enabled
        if previous_policy_enable is not None and enabled != previous_policy_enable:
            replay.reset()
            reset_reason = "policy_enable_change"
        previous_policy_enable = enabled
        previous_gate_t = gate_t
        state_available = bool(np.isfinite(tick_state).all())
        if not enabled:
            replay.reset()
            reset_reason = "policy_disabled"
            tick_state.fill(math.nan)
            state_available = False
        elif not state_available:
            replay.reset()
            reset_reason = "posterior_unavailable_or_stale"
        gate_out = replay.update(tick_state[:3], tick_state[3:])
        raw_projection_available = bool(
            all(math.isfinite(float(raw.get(column, math.nan))) for column in ("pred_y", "pred_z", "pred_t"))
        )
        raw.update(
            {
                "recorded_gate_live": float(gate.gate_live),
                "recorded_gate_engaged": float(gate.gate_engaged),
                "recorded_gate_reason": str(gate.gate_reason),
                "recorded_gate_first_bounce_x": float(gate.gate_first_bounce_x),
                "recorded_gate_own_bounces": float(gate.gate_own_bounces),
                "gate_live": float(gate_out.live),
                "gate_engaged": float(gate_out.engaged),
                "gate_reason": gate_out.reason,
                "gate_first_bounce_x": gate_out.first_bounce_x,
                "gate_own_bounces": float(gate_out.own_bounces),
                "method_gate_live": float(gate_out.live),
                "method_gate_engaged": float(gate_out.engaged),
                "method_gate_reason": gate_out.reason,
                "method_gate_first_bounce_x": gate_out.first_bounce_x,
                "method_gate_own_bounces": float(gate_out.own_bounces),
                "method_gate_live_run": int(gate_out.live_run),
                "method_gate_dead_run": int(gate_out.dead_run),
                "gate_reset_before_tick": float(reset_reason != "none"),
                "gate_reset_reason": reset_reason,
                "state_available": float(state_available),
                "state_reason": "valid" if state_available else reset_reason,
                "raw_filter_projection_available": float(raw_projection_available),
                "raw_filter_failure_reason": str(raw.get("failure_reason", "unknown")),
                **{f"raw_filter_{column}": float(raw.get(column, math.nan)) for column in ("pred_y", "pred_z", "pred_t", "pred_vx", "pred_vy", "pred_vz")},
            }
        )
        if not gate_out.engaged:
            for column in ("pred_y", "pred_z", "pred_t", "pred_vx", "pred_vy", "pred_vz"):
                raw[column] = math.nan
            reason = f"actor_gate_{gate_out.reason}"
            raw["failure_reason"] = reason
            raw["failure_reason_t"] = reason
        cached[int(gate.gate_seq)] = raw
    return cached


def evaluate_trace_mode_bank(
    trace: TraceData,
    params: FilterParams,
    physics: Physics,
    *,
    adaptive: bool,
    baseline_skeleton: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Evaluate one bank candidate on the baseline's exact decision ledger."""

    method = ADAPTIVE_ETA025 if adaptive else MIXTURE_ETA0
    baseline = (
        evaluate_trace_decisions(trace, {}, physics)
        if baseline_skeleton is None
        else baseline_skeleton
    )
    rows: list[dict[str, object]] = []
    truth_keys = ["track", "truth_t"]
    for (track, truth_t), skeleton in baseline.groupby(truth_keys, sort=False):
        group = trace.groups[int(track)]
        states = run_track_mode_bank(
            group, float(truth_t), params, physics, adaptive=adaptive
        )
        truth_row = skeleton.iloc[0]
        matching_truth = trace.truth[
            trace.truth.track.eq(int(track))
            & np.isclose(trace.truth.truth_t, float(truth_t), rtol=0.0, atol=1.0e-9)
        ]
        if len(matching_truth) != 1:
            raise RuntimeError(
                f"expected one truth row trace={trace.path.name} track={track} "
                f"truth_t={truth_t}, got {len(matching_truth)}"
            )
        track_recv_end_t = float(matching_truth.iloc[0].track_recv_end)
        full_track_gates = trace.gates[
            trace.gates.decision_time_s.lt(float(truth_t))
            & trace.gates.decision_time_s.ge(float(truth_row.track_recv_start_t))
            & trace.gates.decision_time_s.le(track_recv_end_t)
        ].drop_duplicates("gate_seq", keep="first")
        replay = _replay_mode_bank_actor_gate(
            states, full_track_gates, trace, method, physics
        )
        for baseline_row in skeleton.itertuples(index=False):
            common = baseline_row._asdict()
            cached = replay.get(int(baseline_row.gate_seq))
            if cached is None:
                raise RuntimeError(
                    f"missing mode-bank actor replay trace={trace.path.name} "
                    f"track={track} gate_seq={int(baseline_row.gate_seq)}"
                )
            rows.append({**common, **cached, "method": method})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        for axis in ("y", "z", "t", "vx", "vy", "vz"):
            frame[f"error_{axis}"] = frame[f"pred_{axis}"] - frame[f"truth_{axis}"]
    return frame


def _admission_ledger(decisions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "trace", "split", "track", "gate_seq", "method", "decision_t",
        "true_horizon_s", "bounce_detect_t", "gate_engaged", "gate_live",
        "gate_reason", "available_yz", "available_t", "pred_y", "pred_z",
        "pred_t", "truth_y", "truth_z", "truth_t", "error_y", "error_z",
        "error_t", "false_accept_yz", "false_accept_t", "failure_reason",
        "failure_reason_t", "state_available", "last_measurement_accepted",
        "last_innovation_m", "mode_effective_ch", "mode_weight_entropy",
        "mode_weight_0", "mode_weight_1", "mode_weight_2",
    ]
    return decisions.reindex(columns=columns)


def _admission_summary(decisions: pd.DataFrame) -> dict[str, object]:
    report: dict[str, object] = {}
    for split, split_frame in decisions.groupby("split", sort=False):
        methods: dict[str, object] = {}
        for method, frame in split_frame.groupby("method", sort=False):
            yz = frame[frame.available_yz]
            timing = frame[frame.available_t]
            yz_error = np.hypot(yz.error_y.to_numpy(float), yz.error_z.to_numpy(float))
            t_error = np.abs(timing.error_t.to_numpy(float))
            methods[str(method)] = {
                "decisions": int(len(frame)),
                "yz_coverage": float(frame.available_yz.mean()) if len(frame) else 0.0,
                "t_coverage": float(frame.available_t.mean()) if len(frame) else 0.0,
                "false_accept_yz_rate_all": float(frame.false_accept_yz.mean()) if len(frame) else 0.0,
                "false_accept_t_rate_all": float(frame.false_accept_t.mean()) if len(frame) else 0.0,
                "yz_mae_m": float(np.mean(yz_error)) if len(yz_error) else math.nan,
                "yz_p95_m": float(np.quantile(yz_error, 0.95)) if len(yz_error) else math.nan,
                "t_mae_s": float(np.mean(t_error)) if len(t_error) else math.nan,
                "t_p95_s": float(np.quantile(t_error, 0.95)) if len(t_error) else math.nan,
            }
        report[str(split)] = methods
    return report


def _atomic_artifact_dir(output_dir: Path, writer) -> None:
    """Write a complete artifact to a sibling temp dir, then rename once."""

    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        writer(temporary)
        if output_dir.exists():
            raise FileExistsError(f"output appeared while writing: {output_dir}")
        os.rename(temporary, output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--validation", type=Path, action="append", default=[])
    parser.add_argument("--test", type=Path, action="append", default=[])
    parser.add_argument("--stress", type=Path, action="append", default=[])
    parser.add_argument("--final-holdout", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hit-plane-x", type=float, default=-1.243)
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
    params = FilterParams(bounce_velocity_std=0.0)
    parts: list[pd.DataFrame] = []
    for trace in traces:
        print(f"[eval baseline/fixed] {trace.split}: {trace.path.name}", flush=True)
        baseline = evaluate_trace_decisions(trace, {}, physics)
        parts.append(baseline)
        for method, ch in ((FIXED_065, 0.65), (FIXED_070, 0.70)):
            evaluated = evaluate_trace_decisions(
                trace, {method: params}, replace(physics, bounce_ch=ch)
            )
            parts.append(evaluated[evaluated.method.eq(method)].copy())
        print(f"[eval mode bank] {trace.split}: {trace.path.name}", flush=True)
        parts.append(
            evaluate_trace_mode_bank(
                trace,
                params,
                physics,
                adaptive=False,
                baseline_skeleton=baseline,
            )
        )
        parts.append(
            evaluate_trace_mode_bank(
                trace,
                params,
                physics,
                adaptive=True,
                baseline_skeleton=baseline,
            )
        )

    thresholds = DiagnosticThresholds()
    decisions = annotate_decision_ledger(pd.concat(parts, ignore_index=True), thresholds)
    engaged = decisions[decisions.gate_engaged.gt(0.5)].copy()
    predictions = bucket_decision_ledger(engaged)
    diagnostics = summarize_decision_diagnostics(engaged, thresholds)
    availability = summarize_decision_diagnostics(decisions, thresholds)
    metrics = summarize_metrics(predictions)
    admission = _admission_ledger(decisions)
    admission_summary = _admission_summary(decisions)

    manifest = {
        "schema": "a1_aekf_static_mode_bank_screen_v1",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "generator_argv": list(sys.argv),
        "purpose": "pure offline mode-bank screen; no online/cloud/robot mutation",
        "methods": [RECORDED_BASELINE, FIXED_065, FIXED_070, MIXTURE_ETA0, ADAPTIVE_ETA025],
        "label_physics": asdict(physics),
        "filter_params": asdict(params),
        "mode_bank_contract": {
            "mode_ch": [0.60, 0.65, 0.70],
            "prior": [0.25, 0.50, 0.25],
            "fixed_mixture_eta": 0.0,
            "adaptive_eta": 0.25,
            "mahalanobis_clip": 16.0,
            "weight_floor": 0.02,
            "bounce_velocity_std": 0.0,
            "mode_transition": "none; one fixed latent mode per ball",
            "shared_innovation_gate": "Euclidean innovation of moment-matched predictive state <= 0.12 m",
            "weight_update": "accepted measurement only and after any mode table-event; reject is no-op; reacquire/reset restores prior",
            "projection": "each mode projects independently; any positive-weight failure is unavailable; fused mean then actor clamp",
            "projection_covariance": (
                "ledger-only surrogate: each projected mode carries its actor-tick "
                "covariance without a hit-plane Jacobian; prediction means/times are "
                "valid screen outputs, but hit-plane covariance is not claimed calibrated"
            ),
        },
        "actor_gate_replay_contract": "same ReplayBallValidityGate and policy reset semantics as fit_aekf_shadow",
        "selection_contract": "development screen only; final holdout remains single-use after model freeze",
        "tool_sources": [
            _dataset_identity(Path(__file__).resolve()),
            _dataset_identity(Path(__file__).with_name("aekf_static_mode_bank.py").resolve()),
            _dataset_identity(Path(__file__).with_name("fit_aekf_shadow.py").resolve()),
            _dataset_identity(Path(__file__).with_name("aekf_gate_replay.py").resolve()),
            _dataset_identity(Path(__file__).parents[2] / "src" / "a1_policy_bridge_cpp.cpp"),
        ],
        "datasets": [
            {
                **_dataset_identity(trace.path),
                "split": trace.split,
                "camera_frames": len(trace.camera),
                "strict_crossings": len(trace.truth),
                "hit_plane_x": physics.hit_plane_x,
                "actor_y_range": list(trace.actor_y_range),
                "actor_z_range": list(trace.actor_z_range),
            }
            for trace in traces
        ],
    }

    def write_artifact(directory: Path) -> None:
        decisions.to_csv(directory / "decision_diagnostics.csv", index=False)
        predictions.to_csv(directory / "predictions.csv", index=False)
        admission.to_csv(directory / "admission_ledger.csv", index=False)
        for filename, value in (
            ("diagnostics.json", diagnostics),
            ("availability_diagnostics.json", availability),
            ("metrics.json", metrics),
            ("admission_summary.json", admission_summary),
            ("dataset_manifest.json", manifest),
        ):
            (directory / filename).write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    _atomic_artifact_dir(args.output_dir, write_artifact)
    print(f"[done] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
