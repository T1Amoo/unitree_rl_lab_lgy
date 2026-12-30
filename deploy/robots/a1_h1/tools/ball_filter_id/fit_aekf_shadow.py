#!/usr/bin/env python3
"""Fit and evaluate an A1 ball AEKF without touching the online ROS chain.

The tool is deliberately prequential:

* measurements are ordered by camera exposure/source time;
* a policy-time prediction may only consume frames whose receive time is not
  later than that policy tick;
* the future hit-plane crossing is used only as an offline label;
* source age is compensated exactly once, by propagating from the latest
  source time directly to the recorded gate/policy time.

The logged ``gate_pred`` is the deployed alpha-beta + MLP baseline.  This means
the comparison does not need to reconstruct or approximate the current ONNX
pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from aekf_diagnostics import (
    DiagnosticThresholds,
    annotate_decision_ledger,
    summarize_decision_diagnostics,
)
from aekf_gate_replay import ReplayBallValidityGate, ReplayGateConfig


DT0_S = 1.0 / 60.0
BUCKETS_S = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
BUCKET_TOL_S = 0.040


@dataclass(frozen=True)
class Physics:
    hit_plane_x: float = -1.243
    table_z: float = 0.78
    table_x_min: float = -1.37
    table_x_max: float = 1.37
    table_y_min: float = -0.7625
    table_y_max: float = 0.7625
    gravity: float = 9.81
    drag_k: float = 0.09910893224020435
    bounce_ch: float = 1.0
    bounce_cv: float = 0.95
    max_projection_s: float = 0.60
    # Future direct-AEKF timing contract.  Camera frames first pass the same
    # source-age window as the deployed camera bridge.  A policy tick may then
    # use the last genuinely accepted posterior for at most the deployed
    # /ball/state receive timeout.  Their sum bounds the one and only direct
    # source-time propagation to the actor tick.
    min_measurement_source_age_s: float = 0.01
    max_measurement_source_age_s: float = 0.09
    max_posterior_recv_age_s: float = 0.16
    max_source_to_tick_s: float = 0.25
    baseline_ball_timeout_s: float = 0.16
    baseline_ball_coast_max_s: float = 0.12
    max_track_gap_s: float = 0.25


LEGACY_BACKHAND_HIT_PLANE_X = -1.243
V7_BACKHAND_HIT_PLANE_X = -1.335682538695


@dataclass(frozen=True)
class FilterParams:
    """Five fitted noise parameters; physics remains frozen in phase one."""

    q_pos_base: float = 1.0e-5
    q_vel_base: float = 4.0e-2
    sigma_x: float = 8.0e-3
    sigma_y: float = 8.0e-3
    sigma_z: float = 1.5e-2
    innovation_limit_m: float = 0.12
    bounce_velocity_std: float = 0.80
    reacquire_innovation_m: float = 0.06
    reacquire_max_speed_mps: float = 8.0
    reacquire_frames: int = 5
    reacquire_max_dt_s: float = 0.10
    post_event_q_vel_scale: float = 1.0
    post_event_window_s: float = 0.10
    camera_world_x: float = -1.8
    far_depth_threshold_m: float = 1.25
    far_r_cov_scale: float = 1.0

    @classmethod
    def from_log10(cls, value: Iterable[float], template: "FilterParams") -> "FilterParams":
        q_pos, q_vel, sx, sy, sz = (10.0 ** float(item) for item in value)
        return replace(
            template,
            q_pos_base=q_pos,
            q_vel_base=q_vel,
            sigma_x=sx,
            sigma_y=sy,
            sigma_z=sz,
        )

    def log10_vector(self) -> np.ndarray:
        return np.log10(
            [self.q_pos_base, self.q_vel_base, self.sigma_x, self.sigma_y, self.sigma_z]
        )


@dataclass
class TraceData:
    path: Path
    split: str
    camera: pd.DataFrame
    gates: pd.DataFrame
    policies: pd.DataFrame
    truth: pd.DataFrame
    groups: dict[int, pd.DataFrame]
    objective_groups: dict[int, np.ndarray]
    actor_y_range: tuple[float, float]
    actor_z_range: tuple[float, float]


@dataclass
class ReacquireCandidate:
    """Strictly causal buffer containing only measurements rejected by the EKF."""

    valid: bool = False
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    source_t: float = math.nan
    first_source_t: float = math.nan
    count: int = 0

    def reset(self) -> None:
        self.valid = False
        self.position.fill(0.0)
        self.velocity.fill(0.0)
        self.source_t = math.nan
        self.first_source_t = math.nan
        self.count = 0


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _camera_contract(columns: set[str]) -> dict[str, str]:
    relative = {
        "seq": "camera_relative_seq",
        "recv": "camera_relative_recv_epoch_ns",
        "source": "camera_relative_source_local_ns",
        "x": "camera_relative_x",
        "y": "camera_relative_y",
        "z": "camera_relative_z",
    }
    missing = [name for name in relative.values() if name not in columns]
    if missing:
        raise ValueError(f"trace has no relative-time camera contract; missing {missing}")
    return relative


def _actor_prediction_ranges(path: Path) -> tuple[tuple[float, float], tuple[float, float]]:
    """Recorded launch contracts; needed for an actor-input-level A/B."""

    name = path.name
    if "a1_backhand_v6_" in name:
        return (-0.22, 0.26), (0.84, 1.32)
    if "a1_backhand_v2_" in name:
        return (-0.06, 0.20), (0.84, 1.38)
    if "a1_backhand_v7_" in name:
        # Frozen from Pingpong_TTRL/legged_lab/physics/a1_backhand_v7_contract.py.
        # These are actor-input clamps, not a range inferred from this trace.
        return (-0.127200167071, 0.352799832929), (
            0.987599246986,
            1.467599246986,
        )
    raise ValueError(
        f"{name}: unknown deployed predictor clamp; add an explicit audited profile before evaluation"
    )


def load_trace(path: Path, split: str, physics: Physics) -> TraceData:
    header = set(pd.read_csv(path, nrows=0).columns)
    camera = _camera_contract(header)
    gate_columns = [
        "gate_seq",
        "gate_recv_epoch_ns",
        "gate_engaged",
        "gate_live",
        "gate_reason",
        "gate_first_bounce_x",
        "gate_own_bounces",
        "gate_ball_stale",
        "gate_pred_x",
        "gate_pred_y",
        "gate_pred_z",
    ]
    ball_columns = [
        "ball_seq",
        "ball_recv_epoch_ns",
        "ball_x",
        "ball_y",
        "ball_z",
        "ball_vx",
        "ball_vy",
        "ball_vz",
    ]
    policy_columns = [
        "policy_enable_seq",
        "policy_enable_recv_epoch_ns",
        "policy_enable",
    ]
    timing_columns = ["timing_seq", "timing_1", "timing_5"]
    required = list(
        dict.fromkeys(
            [
                *camera.values(),
                "policy_enable",
                *gate_columns,
                *ball_columns,
                *policy_columns,
                *timing_columns,
            ]
        )
    )
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")
    data = pd.read_csv(path, usecols=required, low_memory=False)

    camera_seq = _numeric(data, camera["seq"]).fillna(0)
    camera_new = camera_seq.gt(0) & camera_seq.ne(camera_seq.shift())
    cam = data.loc[camera_new, [*camera.values(), "policy_enable"]].copy()
    cam.columns = ["seq", "recv_ns", "source_ns", "x", "y", "z", "policy_enable"]
    for column in cam.columns:
        cam[column] = pd.to_numeric(cam[column], errors="coerce")
    cam = cam.dropna(subset=["seq", "recv_ns", "source_ns", "x", "y", "z"])
    cam["recv_s"] = cam.recv_ns / 1.0e9
    cam["source_s"] = cam.source_ns / 1.0e9
    # /pingpong_location_relative is table-relative; deployment adds this once.
    cam["z"] += 0.76
    source_gap = cam.source_s.diff()
    position_jump = np.sqrt(cam.x.diff() ** 2 + cam.y.diff() ** 2 + cam.z.diff() ** 2)
    cam["track"] = (
        source_gap.isna()
        | source_gap.le(0.0)
        | source_gap.gt(0.25)
        | position_jump.gt(0.35)
    ).cumsum()
    cam = cam.reset_index(drop=True)

    ball_seq = _numeric(data, "ball_seq").fillna(0)
    ball_new = ball_seq.gt(0) & ball_seq.ne(ball_seq.shift())
    balls = data.loc[ball_new, ball_columns].copy()
    for column in ball_columns:
        balls[column] = pd.to_numeric(balls[column], errors="coerce")
    balls = balls.dropna(
        subset=[
            "ball_seq",
            "ball_recv_epoch_ns",
            "ball_x",
            "ball_y",
            "ball_z",
            "ball_vx",
            "ball_vy",
            "ball_vz",
        ]
    ).drop_duplicates("ball_seq", keep="first")
    balls["ball_message_recv_s"] = balls.ball_recv_epoch_ns / 1.0e9
    balls = balls.rename(columns={"ball_seq": "ball_message_seq"}).sort_values(
        "ball_message_recv_s"
    )

    gate_seq = _numeric(data, "gate_seq").fillna(0)
    gate_new = gate_seq.gt(0) & gate_seq.ne(gate_seq.shift())
    gates = data.loc[gate_new, gate_columns].copy()
    for column in gate_columns:
        if column == "gate_reason":
            continue
        gates[column] = pd.to_numeric(gates[column], errors="coerce")
    gates["gate_reason"] = gates.gate_reason.fillna("missing").astype(str)
    timing_seq = _numeric(data, "timing_seq").fillna(0)
    timing_new = timing_seq.gt(0) & timing_seq.ne(timing_seq.shift())
    timings = data.loc[timing_new, timing_columns].copy()
    for column in timing_columns:
        timings[column] = pd.to_numeric(timings[column], errors="coerce")
    timings = timings.dropna(subset=timing_columns).drop_duplicates("timing_seq", keep="first")
    gates = gates.merge(
        timings,
        left_on="gate_seq",
        right_on="timing_seq",
        how="inner",
        validate="one_to_one",
    )
    # timing_1 is stamped after telemetry creation; timing_5 is the compute
    # interval that began immediately before ballStateAtNow()/gate/predictor.
    # Their difference is the closest logged causal policy-input snapshot.
    gates["decision_time_s"] = gates.timing_1 - gates.timing_5 / 1000.0
    gates = gates.dropna(subset=["decision_time_s"]).sort_values("decision_time_s").reset_index(drop=True)
    # The recorder is a wide asynchronous snapshot.  The ball_* values on the
    # row where a gate is first observed are not necessarily the values the
    # policy had at that decision.  Reconstruct the latest ball message that
    # was causally visible at the policy timestamp instead of joining by CSV
    # row; this prevents up to one recorder tick of future-state leakage.
    gates = pd.merge_asof(
        gates.sort_values("decision_time_s"),
        balls[
            [
                "ball_message_seq",
                "ball_message_recv_s",
                "ball_x",
                "ball_y",
                "ball_z",
                "ball_vx",
                "ball_vy",
                "ball_vz",
            ]
        ].sort_values("ball_message_recv_s"),
        left_on="decision_time_s",
        right_on="ball_message_recv_s",
        direction="backward",
        allow_exact_matches=True,
    )
    policy_seq = _numeric(data, "policy_enable_seq").fillna(0)
    policy_new = policy_seq.gt(0) & policy_seq.ne(policy_seq.shift())
    policies = data.loc[policy_new, policy_columns].copy()
    for column in policy_columns:
        policies[column] = pd.to_numeric(policies[column], errors="coerce")
    policies = policies.dropna(subset=policy_columns).drop_duplicates(
        "policy_enable_seq", keep="first"
    )
    policies["policy_enable_recv_s"] = (
        policies.policy_enable_recv_epoch_ns / 1.0e9
    )
    gates = pd.merge_asof(
        gates.sort_values("decision_time_s"),
        policies[
            ["policy_enable_seq", "policy_enable_recv_s", "policy_enable"]
        ].sort_values("policy_enable_recv_s"),
        left_on="decision_time_s",
        right_on="policy_enable_recv_s",
        direction="backward",
        allow_exact_matches=True,
    )

    truth = truth_crossings(cam, physics)
    groups = {
        int(key): value.reset_index(drop=True)
        for key, value in cam.groupby("track", sort=False)
    }
    # The optimizer replays the same tracks hundreds of times. Freeze the
    # online arrival order once and cache only its five numeric input columns.
    objective_groups: dict[int, np.ndarray] = {}
    for track, group in groups.items():
        samples = (
            group.sort_values("recv_s")[["source_s", "recv_s", "x", "y", "z"]]
            .to_numpy(dtype=np.float64, copy=True)
        )
        samples.setflags(write=False)
        objective_groups[track] = samples
    init_ok = [
        _track_has_causal_initial_pair(
            groups[int(row.track)], float(row.truth_t), physics
        )
        for row in truth.itertuples(index=False)
    ]
    truth = truth.loc[init_ok].reset_index(drop=True)
    actor_y_range, actor_z_range = _actor_prediction_ranges(path)
    return TraceData(
        path=path.resolve(),
        split=split,
        camera=cam,
        gates=gates,
        policies=policies.sort_values("policy_enable_recv_s").reset_index(drop=True),
        truth=truth,
        groups=groups,
        objective_groups=objective_groups,
        actor_y_range=actor_y_range,
        actor_z_range=actor_z_range,
    )


def _local_crossing_label(
    group: pd.DataFrame, pair_index: int, physics: Physics
) -> dict[str, float] | None:
    """Fit only incoming samples: four before and the first crossed-plane frame."""

    lo = max(0, pair_index - 4)
    hi = min(len(group), pair_index + 2)
    sample = group.iloc[lo:hi]
    if len(sample) < 5:
        return None
    times = sample.source_s.to_numpy(np.float64)
    if np.any(np.diff(times) <= 0.0) or np.ptp(times) < 0.050:
        return None
    t0 = float(times.mean())
    dt = times - t0
    design = np.column_stack((np.ones(len(dt)), dt))
    x_coeff = np.linalg.lstsq(design, sample.x.to_numpy(float), rcond=None)[0]
    y_coeff = np.linalg.lstsq(design, sample.y.to_numpy(float), rcond=None)[0]
    # Remove known gravity over this short, post-bounce local window.
    z_linear = sample.z.to_numpy(float) + 0.5 * physics.gravity * dt * dt
    z_coeff = np.linalg.lstsq(design, z_linear, rcond=None)[0]
    vx = float(x_coeff[1])
    if not (-8.5 <= vx <= -0.8):
        return None
    crossing_dt = float((physics.hit_plane_x - x_coeff[0]) / vx)
    if crossing_dt < float(dt.min()) - 0.020 or crossing_dt > float(dt.max()) + 0.020:
        return None
    fit = np.column_stack(
        (
            design @ x_coeff,
            design @ y_coeff,
            design @ z_coeff - 0.5 * physics.gravity * dt * dt,
        )
    )
    observed = sample[["x", "y", "z"]].to_numpy(float)
    rmse = float(np.sqrt(np.mean(np.sum((fit - observed) ** 2, axis=1))))
    if rmse > 0.060:
        return None
    truth = {
        "truth_t": t0 + crossing_dt,
        "truth_y": float(y_coeff[0] + y_coeff[1] * crossing_dt),
        "truth_z": float(
            z_coeff[0]
            + z_coeff[1] * crossing_dt
            - 0.5 * physics.gravity * crossing_dt * crossing_dt
        ),
        "truth_vx": vx,
        "truth_vy": float(y_coeff[1]),
        "truth_vz": float(z_coeff[1] - physics.gravity * crossing_dt),
        "truth_rmse": rmse,
    }
    if not (-0.45 <= truth["truth_y"] <= 0.45 and 0.76 <= truth["truth_z"] <= 1.65):
        return None
    return truth


def truth_crossings(camera: pd.DataFrame, physics: Physics) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for track, group in camera.groupby("track", sort=False):
        group = group.reset_index(drop=True)
        if len(group) < 6:
            continue
        x = group.x.to_numpy(float)
        times = group.source_s.to_numpy(float)
        dt = np.diff(times)
        displacement = np.diff(group[["x", "y", "z"]].to_numpy(float), axis=0)
        speed = np.linalg.norm(displacement / dt[:, None], axis=1)
        vx = np.diff(x) / dt
        candidate = np.flatnonzero(
            (x[:-1] > physics.hit_plane_x)
            & (x[1:] <= physics.hit_plane_x)
            & (dt >= 0.005)
            & (dt <= 0.075)
            & np.isfinite(vx)
            & (vx < -0.8)
            & (speed < 12.0)
        )
        if not len(candidate):
            continue
        pair_index = int(candidate[0])
        label = _local_crossing_label(group, pair_index, physics)
        if label is None:
            continue
        causal_history = int((group.recv_s < label["truth_t"]).sum())
        crossing_policy_enabled = float(
            group.iloc[pair_index : pair_index + 2].policy_enable.fillna(0).max()
        )
        if causal_history < 5 or crossing_policy_enabled <= 0.5:
            continue
        label.update(
            track=int(track),
            camera_samples=int(len(group)),
            causal_history=causal_history,
            track_recv_start=float(group.recv_s.min()),
            track_recv_end=float(group.recv_s.max()),
        )
        rows.append(label)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("truth_t").reset_index(drop=True)


def _track_has_causal_initial_pair(
    group: pd.DataFrame, truth_t: float, physics: Physics
) -> bool:
    usable = group[group.source_s < truth_t].sort_values("recv_s").reset_index(drop=True)
    for second_index in range(1, min(len(usable), 6)):
        first = usable.iloc[second_index - 1]
        second = usable.iloc[second_index]
        dt = float(second.source_s - first.source_s)
        if not (0.005 <= dt <= 0.10):
            continue
        p0 = first[["x", "y", "z"]].to_numpy(float)
        p1 = second[["x", "y", "z"]].to_numpy(float)
        velocity = (p1 - p0) / dt
        velocity[2] -= 0.5 * physics.gravity * dt
        if np.isfinite(velocity).all() and np.linalg.norm(velocity) <= 12.0:
            return True
    return False


def _inside_table(position: np.ndarray, physics: Physics) -> bool:
    return bool(
        physics.table_x_min <= position[0] <= physics.table_x_max
        and physics.table_y_min <= position[1] <= physics.table_y_max
    )


def detect_causal_bounce(
    group: pd.DataFrame,
    physics: Physics,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> dict[str, float] | None:
    """Detect a table bounce using only the current and two past raw frames."""

    ordered = group.sort_values("recv_s").reset_index(drop=True)
    for index in range(2, len(ordered)):
        first = ordered.iloc[index - 2]
        middle = ordered.iloc[index - 1]
        current = ordered.iloc[index]
        dt_before = float(middle.source_s - first.source_s)
        dt_after = float(current.source_s - middle.source_s)
        if not (
            thresholds.min_camera_dt_s <= dt_before <= thresholds.max_camera_dt_s
            and thresholds.min_camera_dt_s <= dt_after <= thresholds.max_camera_dt_s
        ):
            continue
        vz_pre = float((middle.z - first.z) / dt_before)
        vz_post = float((current.z - middle.z) / dt_after)
        vx_pre = float((middle.x - first.x) / dt_before)
        vx_post = float((current.x - middle.x) / dt_after)
        if (
            physics.table_x_min <= middle.x <= min(physics.table_x_max, 0.0)
            and physics.table_y_min <= middle.y <= physics.table_y_max
            and min(float(middle.z), float(current.z))
            <= physics.table_z + thresholds.bounce_z_margin_m
            and vz_pre <= -thresholds.bounce_vz_min_mps
            and vz_post >= thresholds.bounce_vz_min_mps
            and vx_pre <= thresholds.bounce_vx_max_mps
            and vx_post <= thresholds.bounce_vx_max_mps
        ):
            return {
                # The event becomes knowable only when the last frame arrives.
                "bounce_detect_t": float(current.recv_s),
                "bounce_source_t": float(middle.source_s),
                "bounce_x": float(middle.x),
                "bounce_y": float(middle.y),
                "bounce_z": float(min(middle.z, current.z)),
                "bounce_vz_pre": vz_pre,
                "bounce_vz_post": vz_post,
            }
    return None


def _acceleration(velocity: np.ndarray, physics: Physics) -> np.ndarray:
    gravity = np.array([0.0, 0.0, -physics.gravity])
    return gravity - physics.drag_k * np.linalg.norm(velocity) * velocity


def propagate(
    state: np.ndarray,
    dt: float,
    physics: Physics,
    *,
    max_step_s: float = 0.006,
    _compute_bounce_jacobian: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """RK4 state propagation with a continuous table event and its Jacobian."""

    initial_state = np.asarray(state, dtype=np.float64).copy()
    output = initial_state.copy()
    total_f = np.eye(6)
    remaining = max(0.0, float(dt))
    bounced = False
    while remaining > 1.0e-10:
        if not np.isfinite(output).all() or np.linalg.norm(output[3:]) > 50.0:
            return np.full(6, np.nan), np.full((6, 6), np.nan), bounced
        step = min(max_step_s, remaining)
        velocity = output[3:].copy()
        speed = max(float(np.linalg.norm(velocity)), 1.0e-9)
        av = -physics.drag_k * (
            speed * np.eye(3) + np.outer(velocity, velocity) / speed
        )
        continuous_a = np.block(
            [[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), av]]
        )
        step_f = np.eye(6) + continuous_a * step + 0.5 * continuous_a @ continuous_a * step**2

        def derivative(value: np.ndarray) -> np.ndarray:
            return np.r_[value[3:], _acceleration(value[3:], physics)]

        k1 = derivative(output)
        k2 = derivative(output + 0.5 * step * k1)
        k3 = derivative(output + 0.5 * step * k2)
        k4 = derivative(output + step * k3)
        proposed = output + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if not np.isfinite(proposed).all():
            return np.full(6, np.nan), np.full((6, 6), np.nan), bounced
        if (
            not bounced
            and output[2] >= physics.table_z
            and proposed[2] < physics.table_z
            and proposed[5] < 0.0
        ):
            fraction = float(
                np.clip(
                    (output[2] - physics.table_z)
                    / max(output[2] - proposed[2], 1.0e-9),
                    0.0,
                    1.0,
                )
            )
            impact = output + fraction * (proposed - output)
            if _inside_table(impact, physics):
                impact[2] = physics.table_z
                impact[3:5] *= physics.bounce_ch
                impact[5] = -physics.bounce_cv * impact[5]
                remainder = step * (1.0 - fraction)
                proposed = impact + remainder * derivative(impact)
                collision_j = np.eye(6)
                collision_j[3, 3] = physics.bounce_ch
                collision_j[4, 4] = physics.bounce_ch
                collision_j[5, 5] = -physics.bounce_cv
                step_f = collision_j @ step_f
                bounced = True
        output = proposed
        total_f = step_f @ total_f
        remaining -= step
    if bounced and _compute_bounce_jacobian:
        # A collision map is not represented correctly by simply left-
        # multiplying the full free-flight F with diag(Ch, Ch, -Cv).  A small
        # discrete-map finite difference captures event-time sensitivity and
        # the pre/post-impact propagation without deriving a fragile saltation
        # matrix by hand.  This branch runs only on the single table event.
        numerical_f = np.empty((6, 6), dtype=np.float64)
        epsilon = np.array([1.0e-5] * 3 + [1.0e-4] * 3)
        for axis in range(6):
            perturbed = initial_state.copy()
            perturbed[axis] += epsilon[axis]
            perturbed_output, _, _ = propagate(
                perturbed,
                dt,
                physics,
                max_step_s=max_step_s,
                _compute_bounce_jacobian=False,
            )
            numerical_f[:, axis] = (perturbed_output - output) / epsilon[axis]
        total_f = numerical_f
    return output, total_f, bounced


def _initial_state(first: pd.Series, second: pd.Series, params: FilterParams, physics: Physics):
    dt = float(second.source_s - first.source_s)
    if not (0.005 <= dt <= 0.10):
        return None
    p0 = first[["x", "y", "z"]].to_numpy(float)
    p1 = second[["x", "y", "z"]].to_numpy(float)
    velocity = (p1 - p0) / dt
    velocity[2] -= 0.5 * physics.gravity * dt
    if (
        not np.isfinite(velocity).all()
        or np.linalg.norm(velocity) > params.reacquire_max_speed_mps
    ):
        return None
    state = np.r_[p1, velocity]
    rdiag = _measurement_rdiag(params, float(p1[0]))
    velocity_var = np.minimum(2.0 * rdiag / dt**2 + 0.25, 9.0)
    covariance = np.diag(np.r_[rdiag, velocity_var])
    position_velocity_cov = np.diag(rdiag / dt)
    covariance[:3, 3:] = position_velocity_cov
    covariance[3:, :3] = position_velocity_cov
    return state, covariance


def _objective_initial_state(
    first: np.ndarray,
    second: np.ndarray,
    params: FilterParams,
    physics: Physics,
) -> tuple[np.ndarray, np.ndarray] | None:
    """NumPy equivalent of ``_initial_state`` for a frozen fit track."""

    dt = float(second[0] - first[0])
    if not (0.005 <= dt <= 0.10):
        return None
    p0 = first[2:5]
    p1 = second[2:5]
    velocity = (p1 - p0) / dt
    velocity[2] -= 0.5 * physics.gravity * dt
    if (
        not np.isfinite(velocity).all()
        or np.linalg.norm(velocity) > params.reacquire_max_speed_mps
    ):
        return None
    state = np.r_[p1, velocity]
    rdiag = _measurement_rdiag(params, float(p1[0]))
    velocity_var = np.minimum(2.0 * rdiag / dt**2 + 0.25, 9.0)
    covariance = np.diag(np.r_[rdiag, velocity_var])
    position_velocity_cov = np.diag(rdiag / dt)
    covariance[:3, 3:] = position_velocity_cov
    covariance[3:, :3] = position_velocity_cov
    return state, covariance


def _start_reacquire_candidate(
    candidate: ReacquireCandidate, measurement: np.ndarray, source_t: float
) -> None:
    candidate.position = np.asarray(measurement, dtype=np.float64).copy()
    candidate.velocity.fill(0.0)
    candidate.source_t = float(source_t)
    candidate.first_source_t = float(source_t)
    candidate.count = 1
    candidate.valid = True


def _measurement_rdiag(params: FilterParams, measurement_x: float) -> np.ndarray:
    """Axis R with one deliberately coarse, predeclared far-depth switch."""

    depth = max(float(measurement_x) - params.camera_world_x, 0.0)
    covariance_scale = (
        params.far_r_cov_scale
        if depth > params.far_depth_threshold_m
        else 1.0
    )
    covariance_scale = max(float(covariance_scale), 1.0e-6)
    return covariance_scale * np.array(
        [params.sigma_x**2, params.sigma_y**2, params.sigma_z**2]
    )


def _update_reacquire_candidate(
    candidate: ReacquireCandidate,
    measurement: np.ndarray,
    source_t: float,
    params: FilterParams,
    physics: Physics,
) -> np.ndarray | None:
    """Implement the future-AEKF five-frame candidate without a double update.

    Every sample sent here has already failed the normal EKF innovation gate.
    A successful return initializes a fresh posterior; the same measurement is
    never also consumed by a Kalman update.  This is intentionally not claimed
    to be byte-for-byte equivalent to the current deployed alpha-beta bridge.
    """

    source_t = float(source_t)
    measurement = np.asarray(measurement, dtype=np.float64)
    if (
        not candidate.valid
        or not math.isfinite(source_t)
        or source_t <= candidate.source_t
        or source_t - candidate.source_t > params.reacquire_max_dt_s
    ):
        _start_reacquire_candidate(candidate, measurement, source_t)
        return None

    dt = source_t - candidate.source_t
    if candidate.count == 1:
        velocity = (measurement - candidate.position) / dt
        # The finite difference is an interval-average velocity.  Express it
        # at the newer sample time, matching the normal two-frame initializer.
        velocity[2] -= 0.5 * physics.gravity * dt
        if (
            not np.isfinite(velocity).all()
            or float(np.linalg.norm(velocity)) > params.reacquire_max_speed_mps
        ):
            _start_reacquire_candidate(candidate, measurement, source_t)
            return None
        candidate.velocity = velocity
    else:
        candidate_state = np.r_[candidate.position, candidate.velocity]
        predicted, _, _ = propagate(candidate_state, dt, physics)
        if not np.isfinite(predicted).all():
            _start_reacquire_candidate(candidate, measurement, source_t)
            return None
        innovation = measurement - predicted[:3]
        if float(np.linalg.norm(innovation)) > params.reacquire_innovation_m:
            _start_reacquire_candidate(candidate, measurement, source_t)
            return None
        candidate.velocity = predicted[3:] + 0.10 * innovation / dt
        speed = float(np.linalg.norm(candidate.velocity))
        if not math.isfinite(speed):
            _start_reacquire_candidate(candidate, measurement, source_t)
            return None
        if speed > params.reacquire_max_speed_mps:
            candidate.velocity *= params.reacquire_max_speed_mps / speed

    candidate.position = measurement.copy()
    candidate.source_t = source_t
    candidate.count += 1
    if candidate.count < params.reacquire_frames:
        return None
    return candidate.velocity.copy()


def _reacquired_covariance(
    params: FilterParams, candidate: ReacquireCandidate
) -> np.ndarray:
    """Conservative covariance for a fresh posterior from rejected samples."""

    span = max(candidate.source_t - candidate.first_source_t, DT0_S)
    rdiag = _measurement_rdiag(params, float(candidate.position[0]))
    velocity_var = np.minimum(2.0 * rdiag / span**2 + 0.25, 9.0)
    covariance = np.diag(np.r_[rdiag, velocity_var])
    position_velocity_cov = np.diag(rdiag / span)
    covariance[:3, 3:] = position_velocity_cov
    covariance[3:, :3] = position_velocity_cov
    return covariance


def run_track_filter(
    group: pd.DataFrame | np.ndarray,
    truth_t: float,
    params: FilterParams,
    physics: Physics,
    *,
    collect_nll: bool = False,
    return_states: bool = True,
) -> tuple[pd.DataFrame, float, int, int]:
    """Return source-time posterior states and optional prequential NLL."""

    # This matches online arrival order.  Source time remains the dynamics
    # clock; a delayed out-of-order source frame is rejected below instead of
    # being silently inserted into an already-consumed posterior.
    objective_array = isinstance(group, np.ndarray)
    if objective_array:
        # Cached rows are already in receive/arrival order. The source-time
        # mask preserves the same prequential cutoff as the DataFrame path.
        source_age = group[:, 1] - group[:, 0]
        usable = group[
            (group[:, 0] < truth_t)
            & (source_age >= physics.min_measurement_source_age_s - 1.0e-6)
            & (source_age <= physics.max_measurement_source_age_s + 1.0e-6)
        ]
    else:
        source_age = group.recv_s - group.source_s
        usable = (
            group[
                (group.source_s < truth_t)
                & source_age.ge(physics.min_measurement_source_age_s - 1.0e-6)
                & source_age.le(physics.max_measurement_source_age_s + 1.0e-6)
            ]
            .sort_values("recv_s")
            .reset_index(drop=True)
        )
    if len(usable) < 3:
        return pd.DataFrame(), math.inf, 0, 0
    initialized = None
    init_second_index = 1
    # A track can start with one stereo reacquisition spike that is still below
    # the coarse 35 cm segmentation threshold.  Search only the first five
    # causal pairs; do not discard an otherwise clean throw or inspect future
    # crossing samples for initialization.
    for second_index in range(1, min(len(usable), 6)):
        if objective_array:
            candidate = _objective_initial_state(
                usable[second_index - 1], usable[second_index], params, physics
            )
        else:
            candidate = _initial_state(
                usable.iloc[second_index - 1], usable.iloc[second_index], params, physics
            )
        if candidate is not None:
            initialized = candidate
            init_second_index = second_index
            break
    if initialized is None:
        return pd.DataFrame(), math.inf, 0, 0
    state, covariance = initialized
    reacquire_candidate = ReacquireCandidate()
    last_source = float(
        usable[init_second_index, 0]
        if objective_array
        else usable.iloc[init_second_index].source_s
    )
    last_accepted_source = last_source
    last_accepted_recv = float(
        usable[init_second_index, 1]
        if objective_array
        else usable.iloc[init_second_index].recv_s
    )
    rows = []
    if return_states:
        initial_rdiag = _measurement_rdiag(params, float(state[0]))
        rows.append(
            {
                "source_s": last_source,
                "recv_s": last_accepted_recv,
                "last_accepted_source_s": last_accepted_source,
                "last_accepted_recv_s": last_accepted_recv,
                "accepted": 1.0,
                "reacquired": 0.0,
                "innovation_norm": math.nan,
                "mahalanobis": math.nan,
                "model_bounced": 0.0,
                "candidate_count": 0,
                "rejected_total": 0,
                "consecutive_rejections": 0,
                "post_event_q_vel_scale_active": 1.0,
                "measurement_sigma_x": math.sqrt(float(initial_rdiag[0])),
                "measurement_sigma_y": math.sqrt(float(initial_rdiag[1])),
                "measurement_sigma_z": math.sqrt(float(initial_rdiag[2])),
                "filter_context": "initialized",
                **{f"s{axis}": float(state[axis]) for axis in range(6)},
            }
        )
    h = np.c_[np.eye(3), np.zeros((3, 3))]
    identity = np.eye(6)
    nll_sum = 0.0
    nll_count = 0
    rejected = 0
    consecutive_rejections = 0
    last_phase_event_source = math.nan
    for index in range(init_second_index + 1, len(usable)):
        row = usable[index] if objective_array else usable.iloc[index]
        source_t = float(row[0] if objective_array else row.source_s)
        recv_t = float(row[1] if objective_array else row.recv_s)
        dt = source_t - last_source
        if dt <= 0.0:
            # Delayed out-of-order camera packet: online code rejects it and
            # keeps the current posterior.
            continue
        if dt > 0.25:
            break
        predicted, transition, model_bounced = propagate(state, dt, physics)
        if (
            not np.isfinite(predicted).all()
            or not np.isfinite(transition).all()
            or float(np.max(np.abs(transition))) > 1.0e6
            or not np.isfinite(covariance).all()
            or float(np.max(np.abs(covariance))) > 1.0e6
        ):
            return pd.DataFrame(), math.inf, nll_count, rejected
        ratio = max(dt / DT0_S, 1.0e-3)
        post_event_active = bool(
            model_bounced
            or (
                math.isfinite(last_phase_event_source)
                and source_t - last_phase_event_source <= params.post_event_window_s
            )
        )
        q_vel_scale = params.post_event_q_vel_scale if post_event_active else 1.0
        q_cov = np.diag(
            [params.q_pos_base * ratio**2] * 3
            + [params.q_vel_base * q_vel_scale * ratio] * 3
        )
        predicted_cov = transition @ covariance @ transition.T + q_cov
        if not np.isfinite(predicted_cov).all():
            return pd.DataFrame(), math.inf, nll_count, rejected
        if model_bounced:
            predicted_cov[3, 3] += 0.04
            predicted_cov[4, 4] += 0.04
            predicted_cov[5, 5] += params.bounce_velocity_std**2

        measurement = row[2:5] if objective_array else row[["x", "y", "z"]].to_numpy(float)
        measurement_rdiag = _measurement_rdiag(params, float(measurement[0]))
        r_cov = np.diag(measurement_rdiag)
        innovation = measurement - h @ predicted
        innovation_cov = h @ predicted_cov @ h.T + r_cov
        sign, logdet = np.linalg.slogdet(innovation_cov)
        if sign <= 0.0 or not np.isfinite(logdet):
            return pd.DataFrame(), math.inf, nll_count, rejected
        mahalanobis = float(innovation @ np.linalg.solve(innovation_cov, innovation))
        if not math.isfinite(mahalanobis):
            return pd.DataFrame(), math.inf, nll_count, rejected
        if collect_nll:
            nll_sum += 0.5 * (logdet + mahalanobis + 3.0 * math.log(2.0 * math.pi))
            nll_count += 1
        innovation_norm = float(np.linalg.norm(innovation))
        accepted = False
        reacquired = False
        if innovation_norm <= params.innovation_limit_m:
            kalman_gain = predicted_cov @ h.T @ np.linalg.inv(innovation_cov)
            state = predicted + kalman_gain @ innovation
            covariance = (
                (identity - kalman_gain @ h)
                @ predicted_cov
                @ (identity - kalman_gain @ h).T
                + kalman_gain @ r_cov @ kalman_gain.T
            )
            accepted = True
            consecutive_rejections = 0
            reacquire_candidate.reset()
        else:
            state = predicted
            covariance = predicted_cov
            rejected += 1
            consecutive_rejections += 1
            candidate_velocity = _update_reacquire_candidate(
                reacquire_candidate, measurement, source_t, params, physics
            )
            if candidate_velocity is not None:
                state = np.r_[measurement, candidate_velocity]
                covariance = _reacquired_covariance(params, reacquire_candidate)
                accepted = True
                reacquired = True
        if model_bounced or reacquired:
            last_phase_event_source = source_t
        if accepted:
            last_accepted_source = source_t
            last_accepted_recv = recv_t
        last_source = source_t
        if return_states:
            rows.append(
                {
                    "source_s": source_t,
                    "recv_s": recv_t,
                    "last_accepted_source_s": last_accepted_source,
                    "last_accepted_recv_s": last_accepted_recv,
                    "accepted": float(accepted),
                    "reacquired": float(reacquired),
                    "innovation_norm": innovation_norm,
                    "mahalanobis": mahalanobis,
                    "model_bounced": float(model_bounced),
                    "candidate_count": int(reacquire_candidate.count),
                    "rejected_total": int(rejected),
                    "consecutive_rejections": int(consecutive_rejections),
                    "post_event_q_vel_scale_active": float(q_vel_scale),
                    "measurement_sigma_x": math.sqrt(float(measurement_rdiag[0])),
                    "measurement_sigma_y": math.sqrt(float(measurement_rdiag[1])),
                    "measurement_sigma_z": math.sqrt(float(measurement_rdiag[2])),
                    "filter_context": (
                        "reacquired_this_frame"
                        if reacquired
                        else (
                            "model_bounced"
                            if model_bounced and accepted
                            else (
                                "accepted"
                                if accepted
                                else "innovation_rejected,reacquire_pending"
                            )
                        )
                    ),
                    **{f"s{axis}": float(state[axis]) for axis in range(6)},
                }
            )
        if reacquired:
            reacquire_candidate.reset()
            consecutive_rejections = 0
    return pd.DataFrame(rows), nll_sum, nll_count, rejected


def project_to_hit_plane_with_reason(
    state: np.ndarray, start_t: float, physics: Physics
) -> tuple[tuple[np.ndarray, float] | None, str]:
    if not np.isfinite(state).all():
        return None, "invalid_state"
    if state[0] <= physics.hit_plane_x:
        return None, "already_past_plane"
    if state[3] >= -0.05:
        return None, "nonincoming_vx"
    value = np.asarray(state, dtype=float).copy()
    elapsed = 0.0
    step = 0.002
    while elapsed < physics.max_projection_s:
        previous = value.copy()
        value, _, _ = propagate(value, step, physics, max_step_s=step)
        if previous[0] > physics.hit_plane_x >= value[0]:
            fraction = float(
                np.clip(
                    (previous[0] - physics.hit_plane_x)
                    / max(previous[0] - value[0], 1.0e-12),
                    0.0,
                    1.0,
                )
            )
            hit = previous + fraction * (value - previous)
            return (hit, start_t + elapsed + fraction * step), "valid"
        elapsed += step
    return None, "no_crossing_within_horizon"


def project_to_hit_plane(
    state: np.ndarray, start_t: float, physics: Physics
) -> tuple[np.ndarray, float] | None:
    result, _ = project_to_hit_plane_with_reason(state, start_t, physics)
    return result


def _trace_objective(trace: TraceData, params: FilterParams, physics: Physics):
    total_nll = 0.0
    total_count = 0
    total_rejected = 0
    for truth in trace.truth.itertuples(index=False):
        _, nll, count, rejected = run_track_filter(
            trace.objective_groups[int(truth.track)],
            float(truth.truth_t),
            params,
            physics,
            collect_nll=True,
            return_states=False,
        )
        if not math.isfinite(nll) or count == 0:
            # Track membership is frozen at load time.  A candidate may not
            # improve its score by becoming unstable and silently dropping a
            # hard trajectory.
            return math.inf, 0, 0
        total_nll += nll
        total_count += count
        total_rejected += rejected
    return total_nll, total_count, total_rejected


def fit_noise_parameters(
    traces: list[TraceData],
    initial: FilterParams,
    physics: Physics,
    *,
    seed: int,
    maxiter: int,
    popsize: int,
    polish: bool,
) -> tuple[FilterParams, dict[str, object]]:
    # Phase-one bounds are intentionally physical and conservative.  The very
    # broad mathematical ranges make a two-frame velocity initialization chase
    # stereo noise until the nonlinear drag integration diverges, which teaches
    # us nothing about a deployable camera filter.
    bounds = [
        (-7.0, -3.0),  # q_pos_base
        (-3.0, 0.0),   # q_vel_base
        (-2.7, -1.3),  # sigma_x: about 2--50 mm
        (-2.7, -1.3),  # sigma_y: about 2--50 mm
        (-2.5, -1.1),  # sigma_z: about 3--79 mm
    ]

    def objective(log_value: np.ndarray) -> float:
        params = FilterParams.from_log10(log_value, initial)
        nll = 0.0
        count = 0
        rejected = 0
        for trace in traces:
            trace_nll, trace_count, trace_rejected = _trace_objective(trace, params, physics)
            if not math.isfinite(trace_nll) or trace_count == 0:
                return 1.0e9
            nll += trace_nll
            count += trace_count
            rejected += trace_rejected
        # Penalize a filter that obtains a good likelihood by coasting through
        # raw measurements rejected by the unchanged online safety contract.
        return nll / count + 2.0 * rejected / count

    initial_score = objective(initial.log10_vector())
    result = differential_evolution(
        objective,
        bounds=bounds,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        # The objective contains hard innovation/reacquisition gates and is
        # therefore not smooth enough to justify SciPy's effectively uncapped
        # default L-BFGS-B polish. Keep it opt-in and record the choice.
        polish=polish,
        updating="immediate",
        workers=1,
        disp=True,
        x0=initial.log10_vector(),
    )
    if not math.isfinite(float(result.fun)) or float(result.fun) >= 1.0e8:
        fitted = initial
        fell_back = True
    else:
        fitted = FilterParams.from_log10(result.x, initial)
        fell_back = False
    report = {
        "method": (
            "differential_evolution_plus_polish"
            if polish
            else "differential_evolution"
        ),
        "seed": seed,
        "maxiter": maxiter,
        "popsize": popsize,
        "polish": polish,
        "initial_objective": float(initial_score),
        "fitted_objective": float(result.fun),
        "success": bool(result.success),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "fell_back_to_initial": fell_back,
    }
    return fitted, report


def _posterior_at_gate(
    states: pd.DataFrame,
    gate_t: float,
    physics: Physics = Physics(),
) -> tuple[pd.Series | None, str]:
    if states.empty or "recv_s" not in states.columns:
        return None, "no_filter_state"
    eligible = states[states.recv_s <= gate_t]
    if eligible.empty:
        return None, "no_received_posterior"
    row = eligible.iloc[-1]
    freshness_recv_s = float(row.get("last_accepted_recv_s", row.recv_s))
    if gate_t - freshness_recv_s > physics.max_posterior_recv_age_s:
        return None, "stale_posterior"
    return row, "valid"


def _latest_posterior(
    states: pd.DataFrame,
    gate_t: float,
    physics: Physics = Physics(),
) -> pd.Series | None:
    row, _ = _posterior_at_gate(states, gate_t, physics)
    return row


def _baseline_time_with_reason(
    gate: pd.Series, physics: Physics
) -> tuple[float, str]:
    ball_values = pd.to_numeric(
        gate[["ball_x", "ball_y", "ball_z", "ball_vx", "ball_vy", "ball_vz"]],
        errors="coerce",
    ).to_numpy(float)
    message_recv_s = float(gate.get("ball_message_recv_s", math.nan))
    decision_t = float(gate.decision_time_s)
    if not np.isfinite(ball_values).all() or not math.isfinite(message_recv_s):
        return math.nan, "baseline_no_causal_ball_state"
    message_age_s = decision_t - message_recv_s
    if message_age_s < -1.0e-6:
        return math.nan, "baseline_ball_state_after_decision"
    if message_age_s > physics.baseline_ball_timeout_s:
        return math.nan, "baseline_ball_state_stale"

    # Reproduce the policy bridge's causal receive-time coast before projecting
    # the same state to the hit plane.  The deployed baseline uses no quadratic
    # drag in this second coast stage and caps it at 120 ms.
    baseline_physics = replace(physics, drag_k=0.0)
    state_at_decision, _, _ = propagate(
        ball_values,
        min(max(message_age_s, 0.0), physics.baseline_ball_coast_max_s),
        baseline_physics,
    )
    projected, reason = project_to_hit_plane_with_reason(
        state_at_decision, decision_t, baseline_physics
    )
    if projected is None:
        return math.nan, f"baseline_{reason}"
    return float(projected[1]), "valid"


def _baseline_time(gate: pd.Series, physics: Physics) -> float:
    value, _ = _baseline_time_with_reason(gate, physics)
    return value


def _baseline_prediction_is_plausible(
    gate: pd.Series,
    physics: Physics,
    actor_y_range: tuple[float, float],
    actor_z_range: tuple[float, float],
) -> bool:
    """Reject finite predictor sentinels as unavailable actor predictions."""

    if float(gate.gate_engaged) <= 0.5:
        return False
    prediction = pd.to_numeric(
        gate[["gate_pred_x", "gate_pred_y", "gate_pred_z"]], errors="coerce"
    ).to_numpy(float)
    if not np.isfinite(prediction).all():
        return False
    return bool(
        abs(float(prediction[0]) - physics.hit_plane_x) <= 5.0e-3
        and actor_y_range[0] - 1.0e-6
        <= float(prediction[1])
        <= actor_y_range[1] + 1.0e-6
        and actor_z_range[0] - 1.0e-6
        <= float(prediction[2])
        <= actor_z_range[1] + 1.0e-6
    )


def _prediction_from_filter_state(
    common: dict[str, object],
    states: pd.DataFrame,
    gate: pd.Series,
    trace: TraceData,
    method: str,
    physics: Physics,
) -> dict[str, object]:
    gate_t = float(gate.decision_time_s)
    posterior, posterior_reason = _posterior_at_gate(states, gate_t, physics)
    if posterior is None:
        return {
            **common,
            "method": method,
            "failure_reason": posterior_reason,
            "failure_reason_t": posterior_reason,
        }

    state_source_age_s = gate_t - float(posterior.source_s)
    state_recv_age_s = gate_t - float(posterior.recv_s)
    last_accepted_source_s = float(
        posterior.get("last_accepted_source_s", posterior.source_s)
    )
    last_accepted_recv_s = float(
        posterior.get("last_accepted_recv_s", posterior.recv_s)
    )
    source_age_s = gate_t - last_accepted_source_s
    recv_age_s = gate_t - last_accepted_recv_s
    posterior_diagnostics = {
        "posterior_source_s": float(posterior.source_s),
        "posterior_recv_s": float(posterior.recv_s),
        "state_source_age_s": state_source_age_s,
        "state_recv_age_s": state_recv_age_s,
        "last_accepted_source_s": last_accepted_source_s,
        "last_accepted_recv_s": last_accepted_recv_s,
        "source_age_s": source_age_s,
        "recv_age_s": recv_age_s,
        "source_age_capped": 0.0,
        "last_innovation_m": float(posterior.get("innovation_norm", math.nan)),
        "last_mahalanobis": float(posterior.get("mahalanobis", math.nan)),
        "last_measurement_accepted": float(posterior.get("accepted", 0.0)),
        "consecutive_rejections": int(
            posterior.get("consecutive_rejections", 0)
        ),
        "candidate_count": int(posterior.get("candidate_count", 0)),
        "post_event_q_vel_scale_active": float(
            posterior.get("post_event_q_vel_scale_active", 1.0)
        ),
        "measurement_sigma_x": float(
            posterior.get("measurement_sigma_x", math.nan)
        ),
        "measurement_sigma_y": float(
            posterior.get("measurement_sigma_y", math.nan)
        ),
        "measurement_sigma_z": float(
            posterior.get("measurement_sigma_z", math.nan)
        ),
        "filter_context": str(posterior.get("filter_context", "unknown")),
    }
    if state_source_age_s < -1.0e-6 or source_age_s < -1.0e-6:
        return {
            **common,
            **posterior_diagnostics,
            "method": method,
            "failure_reason": "source_time_after_decision",
            "failure_reason_t": "source_time_after_decision",
        }
    if source_age_s > physics.max_source_to_tick_s:
        return {
            **common,
            **posterior_diagnostics,
            "method": method,
            "failure_reason": "source_age_exceeded",
            "failure_reason_t": "source_age_exceeded",
        }
    state = posterior[[f"s{axis}" for axis in range(6)]].to_numpy(float)
    state_at_tick, _, _ = propagate(
        state,
        max(state_source_age_s, 0.0),
        physics,
    )
    tick_state_diagnostics = {
        "tick_state_x": float(state_at_tick[0]),
        "tick_state_y": float(state_at_tick[1]),
        "tick_state_z": float(state_at_tick[2]),
        "tick_state_vx": float(state_at_tick[3]),
        "tick_state_vy": float(state_at_tick[4]),
        "tick_state_vz": float(state_at_tick[5]),
    }
    projected, projection_reason = project_to_hit_plane_with_reason(
        state_at_tick, gate_t, physics
    )
    eligible = states[states.recv_s <= gate_t]
    reacquired = eligible[eligible.reacquired.gt(0.5)] if "reacquired" in eligible else eligible.iloc[0:0]
    last_reacquire_source_s = (
        float(reacquired.iloc[-1].source_s) if not reacquired.empty else math.nan
    )
    diagnostics = {
        **posterior_diagnostics,
        **tick_state_diagnostics,
        "last_reacquired": float(posterior.get("reacquired", 0.0)),
        "last_reacquire_source_s": last_reacquire_source_s,
        "time_since_reacquire_s": (
            gate_t - last_reacquire_source_s
            if math.isfinite(last_reacquire_source_s)
            else math.nan
        ),
    }
    if projected is None:
        return {
            **common,
            **diagnostics,
            "method": method,
            "failure_reason": projection_reason,
            "failure_reason_t": projection_reason,
        }
    hit_state, hit_t = projected
    return {
        **common,
        **diagnostics,
        "method": method,
        "raw_pred_y": float(hit_state[1]),
        "raw_pred_z": float(hit_state[2]),
        "pred_y": float(np.clip(hit_state[1], *trace.actor_y_range)),
        "pred_z": float(np.clip(hit_state[2], *trace.actor_z_range)),
        "pred_t": float(hit_t),
        "pred_vx": float(hit_state[3]),
        "pred_vy": float(hit_state[4]),
        "pred_vz": float(hit_state[5]),
        "failure_reason": "valid",
        "failure_reason_t": "valid",
    }


_ACTOR_PREDICTION_COLUMNS = (
    "pred_y",
    "pred_z",
    "pred_t",
    "pred_vx",
    "pred_vy",
    "pred_vz",
)


def _policy_transition_between(
    policies: pd.DataFrame,
    previous_t: float,
    current_t: float,
    starting_enabled: bool,
) -> tuple[bool, bool]:
    """Replay every policy event, including false->true between gate ticks."""

    enabled = bool(starting_enabled)
    transitioned = False
    events = policies[
        policies.policy_enable_recv_s.gt(previous_t)
        & policies.policy_enable_recv_s.le(current_t)
    ].sort_values(["policy_enable_recv_s", "policy_enable_seq"])
    for event in events.itertuples(index=False):
        next_enabled = bool(float(event.policy_enable) > 0.5)
        transitioned |= next_enabled != enabled
        enabled = next_enabled
    return transitioned, enabled


def _replay_filter_actor_gate(
    states: pd.DataFrame,
    gates: pd.DataFrame,
    trace: TraceData,
    method: str,
    physics: Physics,
) -> dict[int, dict[str, object]]:
    """Warm up a clean-track C++-equivalent gate, then cache every tick."""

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
        raw = _prediction_from_filter_state(
            {}, states, gate, trace, method, physics
        )
        state = np.array(
            [
                raw.get("tick_state_x", math.nan),
                raw.get("tick_state_y", math.nan),
                raw.get("tick_state_z", math.nan),
                raw.get("tick_state_vx", math.nan),
                raw.get("tick_state_vy", math.nan),
                raw.get("tick_state_vz", math.nan),
            ],
            dtype=np.float64,
        )
        enabled_value = float(gate.get("policy_enable", math.nan))
        enabled = bool(math.isfinite(enabled_value) and enabled_value > 0.5)
        reset_reason = "none"
        gate_t = float(gate.decision_time_s)
        if previous_gate_t is not None and previous_policy_enable is not None:
            transitioned, event_enabled = _policy_transition_between(
                trace.policies,
                previous_gate_t,
                gate_t,
                previous_policy_enable,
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
        state_available = bool(np.isfinite(state).all())
        if not enabled:
            replay.reset()
            reset_reason = "policy_disabled"
            state.fill(math.nan)
            state_available = False
        elif not state_available:
            # C++ ball-stale handling resets before update(NaN), bypassing coast.
            replay.reset()
            reset_reason = "posterior_unavailable_or_stale"
        gate_out = replay.update(state[:3], state[3:])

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
                "state_reason": (
                    "valid" if state_available else reset_reason
                ),
                "raw_filter_projection_available": float(raw_projection_available),
                "raw_filter_failure_reason": str(raw.get("failure_reason", "unknown")),
                **{
                    f"raw_filter_{column}": float(raw.get(column, math.nan))
                    for column in _ACTOR_PREDICTION_COLUMNS
                },
            }
        )
        if not gate_out.engaged:
            for column in _ACTOR_PREDICTION_COLUMNS:
                raw[column] = math.nan
            reason = f"actor_gate_{gate_out.reason}"
            raw["failure_reason"] = reason
            raw["failure_reason_t"] = reason
        cached[int(gate.gate_seq)] = raw
    return cached


def evaluate_trace_decisions(
    trace: TraceData,
    parameter_sets: dict[str, FilterParams],
    physics: Physics,
) -> pd.DataFrame:
    """Evaluate every recorded gate tick in a strict crossing's causal window."""

    rows: list[dict[str, object]] = []
    for truth in trace.truth.itertuples(index=False):
        track = int(truth.track)
        group = trace.groups[track]
        detected_bounce = detect_causal_bounce(group, physics)
        bounce_late = bool(
            detected_bounce is not None
            and float(detected_bounce["bounce_detect_t"]) >= float(truth.truth_t)
        )
        bounce = detected_bounce if detected_bounce is not None and not bounce_late else None
        bounce_values = bounce or {}
        detected_bounce_values = detected_bounce or {}
        track_window_start_t = max(
            float(truth.track_recv_start), float(truth.truth_t) - 0.65
        )
        states_by_method: dict[str, pd.DataFrame] = {}
        for method, params in parameter_sets.items():
            states, _, _, _ = run_track_filter(
                group, float(truth.truth_t), params, physics, collect_nll=False
            )
            states_by_method[method] = states
        full_track_gates = trace.gates[
            (trace.gates.decision_time_s < float(truth.truth_t))
            & (trace.gates.decision_time_s >= float(truth.track_recv_start))
            & (trace.gates.decision_time_s <= float(truth.track_recv_end))
        ].drop_duplicates("gate_seq", keep="first")
        replay_by_method = {
            method: _replay_filter_actor_gate(
                states,
                full_track_gates,
                trace,
                method,
                physics,
            )
            for method, states in states_by_method.items()
        }
        # Gate state is warmed from the clean camera-track boundary above; only
        # after that do we crop to the fixed admission metric window.
        gates = full_track_gates[
            full_track_gates.decision_time_s >= track_window_start_t
        ]
        for gate in gates.itertuples(index=False):
            gate = pd.Series(gate._asdict())
            gate_t = float(gate.decision_time_s)
            horizon = float(truth.truth_t) - gate_t
            common: dict[str, object] = {
                "trace": trace.path.name,
                "split": trace.split,
                "track": track,
                "gate_seq": int(gate.gate_seq),
                "truth_t": float(truth.truth_t),
                "truth_y": float(truth.truth_y),
                "truth_z": float(truth.truth_z),
                "truth_vx": float(truth.truth_vx),
                "truth_vy": float(truth.truth_vy),
                "truth_vz": float(truth.truth_vz),
                "truth_rmse": float(truth.truth_rmse),
                "decision_t": gate_t,
                "true_horizon_s": horizon,
                "track_window_start_t": track_window_start_t,
                "track_recv_start_t": float(truth.track_recv_start),
                "bounce_detected": float(detected_bounce is not None),
                "bounce_detection_late": float(bounce_late),
                "bounce_eligible": float(bounce is not None),
                "bounce_detect_t_raw": float(
                    detected_bounce_values.get("bounce_detect_t", math.nan)
                ),
                "bounce_source_t_raw": float(
                    detected_bounce_values.get("bounce_source_t", math.nan)
                ),
                "bounce_detect_t": float(
                    bounce_values.get("bounce_detect_t", math.nan)
                ),
                "bounce_source_t": float(
                    bounce_values.get("bounce_source_t", math.nan)
                ),
                "bounce_x": float(bounce_values.get("bounce_x", math.nan)),
                "bounce_y": float(bounce_values.get("bounce_y", math.nan)),
                "bounce_z": float(bounce_values.get("bounce_z", math.nan)),
                "since_bounce_s": (
                    gate_t - float(bounce_values["bounce_detect_t"])
                    if "bounce_detect_t" in bounce_values
                    else math.nan
                ),
                "gate_engaged": float(gate.gate_engaged),
                "gate_live": float(gate.gate_live),
                "gate_reason": str(gate.gate_reason),
                "gate_ball_stale": float(gate.gate_ball_stale),
                "gate_first_bounce_x": float(gate.gate_first_bounce_x),
                "gate_own_bounces": float(gate.gate_own_bounces),
                "recorded_gate_live": float(gate.gate_live),
                "recorded_gate_engaged": float(gate.gate_engaged),
                "recorded_gate_reason": str(gate.gate_reason),
                "recorded_gate_first_bounce_x": float(gate.gate_first_bounce_x),
                "recorded_gate_own_bounces": float(gate.gate_own_bounces),
                "method_gate_live": float(gate.gate_live),
                "method_gate_engaged": float(gate.gate_engaged),
                "method_gate_reason": str(gate.gate_reason),
                "method_gate_first_bounce_x": float(gate.gate_first_bounce_x),
                "method_gate_own_bounces": float(gate.gate_own_bounces),
                "method_gate_live_run": math.nan,
                "method_gate_dead_run": math.nan,
                "gate_reset_before_tick": 0.0,
                "gate_reset_reason": "recorded_baseline",
                "state_available": math.nan,
                "state_reason": "recorded_baseline",
                "policy_enable_at_decision": float(
                    gate.get("policy_enable", math.nan)
                ),
                "pred_y": math.nan,
                "pred_z": math.nan,
                "pred_t": math.nan,
                "pred_vx": math.nan,
                "pred_vy": math.nan,
                "pred_vz": math.nan,
                "failure_reason": "unknown",
                "failure_reason_t": "unknown",
                "source_age_s": math.nan,
                "recv_age_s": math.nan,
                "source_age_capped": 0.0,
                "posterior_source_s": math.nan,
                "posterior_recv_s": math.nan,
                "state_source_age_s": math.nan,
                "state_recv_age_s": math.nan,
                "last_accepted_source_s": math.nan,
                "last_accepted_recv_s": math.nan,
                "last_innovation_m": math.nan,
                "last_mahalanobis": math.nan,
                "last_measurement_accepted": math.nan,
                "consecutive_rejections": 0,
                "candidate_count": 0,
                "post_event_q_vel_scale_active": math.nan,
                "measurement_sigma_x": math.nan,
                "measurement_sigma_y": math.nan,
                "measurement_sigma_z": math.nan,
                "filter_context": "baseline",
                "last_reacquired": 0.0,
                "last_reacquire_source_s": math.nan,
                "time_since_reacquire_s": math.nan,
                "tick_state_x": math.nan,
                "tick_state_y": math.nan,
                "tick_state_z": math.nan,
                "tick_state_vx": math.nan,
                "tick_state_vy": math.nan,
                "tick_state_vz": math.nan,
                "raw_filter_projection_available": 0.0,
                "raw_filter_failure_reason": "recorded_baseline",
                "raw_filter_pred_y": math.nan,
                "raw_filter_pred_z": math.nan,
                "raw_filter_pred_t": math.nan,
                "raw_filter_pred_vx": math.nan,
                "raw_filter_pred_vy": math.nan,
                "raw_filter_pred_vz": math.nan,
            }
            baseline_valid = _baseline_prediction_is_plausible(
                gate,
                physics,
                trace.actor_y_range,
                trace.actor_z_range,
            )
            if baseline_valid:
                baseline_reason = "valid"
            elif float(gate.gate_engaged) > 0.5:
                baseline_reason = "baseline_invalid_or_sentinel_prediction"
            else:
                baseline_reason = f"baseline_{gate.gate_reason}"
            if baseline_valid:
                baseline_t, baseline_t_reason = _baseline_time_with_reason(
                    gate, physics
                )
            else:
                baseline_t, baseline_t_reason = math.nan, baseline_reason
            rows.append(
                {
                    **common,
                    "method": "current_alpha_beta_mlp",
                    "pred_y": float(gate.gate_pred_y) if baseline_valid else math.nan,
                    "pred_z": float(gate.gate_pred_z) if baseline_valid else math.nan,
                    "pred_t": baseline_t,
                    "raw_filter_projection_available": float(baseline_valid),
                    "raw_filter_failure_reason": baseline_reason,
                    "raw_filter_pred_y": (
                        float(gate.gate_pred_y) if baseline_valid else math.nan
                    ),
                    "raw_filter_pred_z": (
                        float(gate.gate_pred_z) if baseline_valid else math.nan
                    ),
                    "raw_filter_pred_t": baseline_t,
                    "failure_reason": baseline_reason,
                    "failure_reason_t": baseline_t_reason,
                }
            )
            for method in parameter_sets:
                cached = replay_by_method[method].get(int(gate.gate_seq))
                if cached is None:
                    raise RuntimeError(
                        f"missing actor-gate replay for {trace.path.name} "
                        f"track={track} gate_seq={int(gate.gate_seq)} method={method}"
                    )
                rows.append({**common, **cached})

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["error_y"] = frame.pred_y - frame.truth_y
        frame["error_z"] = frame.pred_z - frame.truth_z
        frame["error_t"] = frame.pred_t - frame.truth_t
        frame["error_vx"] = frame.pred_vx - frame.truth_vx
        frame["error_vy"] = frame.pred_vy - frame.truth_vy
        frame["error_vz"] = frame.pred_vz - frame.truth_vz
    return frame


def bucket_decision_ledger(decisions: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    truth_keys = ["trace", "track", "truth_t"]
    for _, truth_frame in decisions.groupby(truth_keys, sort=False):
        gates = truth_frame[
            ["gate_seq", "true_horizon_s"]
        ].drop_duplicates("gate_seq", keep="first")
        for bucket_s in BUCKETS_S:
            if gates.empty:
                continue
            gate_index = (gates.true_horizon_s - bucket_s).abs().idxmin()
            selected_gate = gates.loc[gate_index]
            if abs(float(selected_gate.true_horizon_s) - bucket_s) > BUCKET_TOL_S:
                continue
            selected = truth_frame[
                truth_frame.gate_seq.eq(int(selected_gate.gate_seq))
            ].copy()
            selected["bucket_ms"] = int(round(bucket_s * 1000.0))
            rows.append(selected)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def evaluate_trace(
    trace: TraceData,
    parameter_sets: dict[str, FilterParams],
    physics: Physics,
) -> pd.DataFrame:
    return bucket_decision_ledger(
        evaluate_trace_decisions(trace, parameter_sets, physics)
    )


def _metric_dict(frame: pd.DataFrame) -> dict[str, float | int]:
    result: dict[str, float | int] = {"n": int(len(frame))}
    for axis in ("y", "z", "t", "vx", "vy", "vz"):
        values = np.abs(pd.to_numeric(frame[f"error_{axis}"], errors="coerce").to_numpy(float))
        values = values[np.isfinite(values)]
        result[f"{axis}_n"] = int(len(values))
        result[f"{axis}_mae"] = float(np.mean(values)) if len(values) else math.nan
        result[f"{axis}_p95"] = float(np.quantile(values, 0.95)) if len(values) else math.nan
    result["y_bias"] = float(frame.error_y.mean())
    result["z_bias"] = float(frame.error_z.mean())
    yz_valid = np.isfinite(frame.pred_y.to_numpy(float)) & np.isfinite(
        frame.pred_z.to_numpy(float)
    )
    result["yz_coverage"] = float(yz_valid.mean()) if len(frame) else 0.0
    result["t_coverage"] = float(np.isfinite(frame.pred_t.to_numpy(float)).mean()) if len(frame) else 0.0
    return result


def summarize_metrics(predictions: pd.DataFrame) -> dict[str, object]:
    report: dict[str, object] = {}
    for split, split_frame in predictions.groupby("split"):
        split_report: dict[str, object] = {}
        for bucket, bucket_frame in split_frame.groupby("bucket_ms"):
            method_names = set(bucket_frame.method.unique())
            key_columns = ["trace", "track", "bucket_ms", "gate_seq"]
            yz_ok_keys: set[tuple[object, ...]] = set()
            t_ok_keys: set[tuple[object, ...]] = set()
            for key, decision in bucket_frame.groupby(key_columns, sort=False):
                if set(decision.method.unique()) != method_names:
                    continue
                if np.isfinite(decision[["pred_y", "pred_z"]].to_numpy(float)).all():
                    yz_ok_keys.add(tuple(key if isinstance(key, tuple) else (key,)))
                if np.isfinite(decision.pred_t.to_numpy(float)).all():
                    t_ok_keys.add(tuple(key if isinstance(key, tuple) else (key,)))

            methods = {}
            for method, method_frame in bucket_frame.groupby("method"):
                value = _metric_dict(method_frame)
                row_keys = [tuple(row) for row in method_frame[key_columns].itertuples(index=False, name=None)]
                paired_yz = method_frame[[key in yz_ok_keys for key in row_keys]]
                paired_t = method_frame[[key in t_ok_keys for key in row_keys]]
                value["paired_yz_n"] = int(len(paired_yz))
                value["paired_t_n"] = int(len(paired_t))
                if len(paired_yz):
                    value["paired_y_mae"] = float(np.mean(np.abs(paired_yz.error_y)))
                    value["paired_z_mae"] = float(np.mean(np.abs(paired_yz.error_z)))
                    value["paired_y_p95"] = float(np.quantile(np.abs(paired_yz.error_y), 0.95))
                    value["paired_z_p95"] = float(np.quantile(np.abs(paired_yz.error_z), 0.95))
                else:
                    for name in ("paired_y_mae", "paired_z_mae", "paired_y_p95", "paired_z_p95"):
                        value[name] = math.nan
                if len(paired_t):
                    value["paired_t_mae"] = float(np.mean(np.abs(paired_t.error_t)))
                    value["paired_t_p95"] = float(np.quantile(np.abs(paired_t.error_t), 0.95))
                else:
                    value["paired_t_mae"] = math.nan
                    value["paired_t_p95"] = math.nan
                methods[str(method)] = value
            split_report[str(int(bucket))] = methods
        report[str(split)] = split_report
    return report


def _plot_metrics(predictions: pd.DataFrame, output: Path) -> None:
    methods = list(predictions.method.drop_duplicates())
    colors = {
        "current_alpha_beta_mlp": "#444444",
        "aekf_initial": "#e67e22",
        "aekf_fitted": "#1f77b4",
    }
    splits = list(predictions.split.drop_duplicates())
    fig, axes = plt.subplots(len(splits), 3, figsize=(13, 4 * len(splits)), squeeze=False)
    for row_index, split in enumerate(splits):
        selected = predictions[predictions.split == split]
        for column_index, axis_name in enumerate(("y", "z", "t")):
            ax = axes[row_index, column_index]
            key_columns = ["trace", "track", "bucket_ms", "gate_seq"]
            expected_methods = set(selected.method.unique())
            valid_keys: set[tuple[object, ...]] = set()
            for key, decision in selected.groupby(key_columns, sort=False):
                if set(decision.method.unique()) != expected_methods:
                    continue
                columns = ["pred_t"] if axis_name == "t" else ["pred_y", "pred_z"]
                if np.isfinite(decision[columns].to_numpy(float)).all():
                    valid_keys.add(tuple(key if isinstance(key, tuple) else (key,)))
            for method in methods:
                values = selected[selected.method == method]
                row_keys = [
                    tuple(row)
                    for row in values[key_columns].itertuples(index=False, name=None)
                ]
                values = values[[key in valid_keys for key in row_keys]]
                grouped = values.groupby("bucket_ms")[f"error_{axis_name}"].apply(
                    lambda value: np.nanmean(np.abs(value.to_numpy(float)))
                )
                if grouped.empty:
                    continue
                scale = 1000.0 if axis_name == "t" else 100.0
                ax.plot(
                    grouped.index,
                    grouped.values * scale,
                    marker="o",
                    label=method,
                    color=colors.get(method),
                )
            unit = "ms" if axis_name == "t" else "cm"
            ax.set_title(f"{split}: paired {axis_name} MAE")
            ax.set_xlabel("true time to hit (ms)")
            ax.set_ylabel(unit)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _write_report_markdown(
    output: Path,
    traces: list[TraceData],
    initial: FilterParams,
    fitted: FilterParams,
    optimizer: dict[str, object],
    metrics: dict[str, object],
    engaged_diagnostics: dict[str, object],
    availability_diagnostics: dict[str, object],
) -> None:
    lines = [
        "# A1 反手 Kalman 路线首轮离线拟合",
        "",
        "本结果是只读影子回放；未修改在线相机、ROS、FSM、真机部署或云端训练。",
        "",
        "## 数据",
        "",
    ]
    for trace in traces:
        lines.append(
            f"- {trace.split}: `{trace.path}`，raw frames={len(trace.camera)}，"
            f"strict crossings={len(trace.truth)}"
        )
    lines += [
        "",
        "明确排除 20260810 record02（重新标定前 y 外参异常）。v6 标签面固定为 x=-1.243；"
        "v7 新姿势必须另用 x=-1.335682538695，禁止混标。",
        "",
        "## 参数",
        "",
        f"- 初始：`{json.dumps(asdict(initial), ensure_ascii=False)}`",
        f"- 拟合：`{json.dumps(asdict(fitted), ensure_ascii=False)}`",
        f"- 优化器：`{json.dumps(optimizer, ensure_ascii=False)}`",
        "",
        "## 逐桶指标",
        "",
        "完整结构见 `metrics.json`；下表给各 split 的 y/z/t MAE。",
        "",
        "| split | lead | method | decisions | coverage | paired n | paired y MAE cm | paired z MAE cm | paired t MAE ms |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, buckets in metrics.items():
        for bucket, methods in buckets.items():
            for method, value in methods.items():
                lines.append(
                    f"| {split} | {bucket} | {method} | {value['n']} | "
                    f"{100.0 * value['yz_coverage']:.1f}% | {value['paired_yz_n']} | "
                    f"{100.0 * value['paired_y_mae']:.2f} | "
                    f"{100.0 * value['paired_z_mae']:.2f} | "
                    f"{1000.0 * value['paired_t_mae']:.1f} |"
                )
    lines += [
        "",
        "## 全决策诊断",
        "",
        "误差/覆盖率按各 method 自己的 actor gate 计算；baseline 使用日志中的真实 gate，"
        "AEKF 使用当前 C++ 等价的 clean-track 重放 gate，不会再复制 baseline gate，也不会只用 "
        "`gate_live` 过滤掉失败帧。首次可用与反弹后输出恢复另用严格 crossing 窗口内的全部 "
        "gate tick，见 `availability_diagnostics.json`。逐行证据见 "
        "`decision_diagnostics.csv`。",
        "",
        "| split | method | yz coverage | t coverage | false yz / decision | false t / decision |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split, split_report in engaged_diagnostics["splits"].items():
        for method, value in split_report["methods"].items():
            lines.append(
                f"| {split} | {method} | {100.0 * value['coverage_yz']:.1f}% | "
                f"{100.0 * value['coverage_t']:.1f}% | "
                f"{100.0 * value['false_accept_yz_per_decision']:.1f}% | "
                f"{100.0 * value['false_accept_t_per_decision']:.1f}% |"
            )
    lines += [
        "",
        "| split | method | first yz P95 ms | first t P95 ms | post-bounce yz available/censored |",
        "|---|---|---:|---:|---:|",
    ]
    for split, split_report in availability_diagnostics["splits"].items():
        for method, value in split_report["methods"].items():
            bounce = value["bounce_reacquire_yz_100ms"]
            lines.append(
                f"| {split} | {method} | "
                f"{value['first_available_yz']['latency_ms_p95']:.1f} | "
                f"{value['first_available_t']['latency_ms_p95']:.1f} | "
                f"{bounce['captured']}/{bounce['censored']} |"
            )
    lines += [
        "",
        "## 当前结论",
        "",
        "本轮参数合同由上面的 initial/fitted 参数完整定义；若 `post_event_q_vel_scale` "
        "或 `far_r_cov_scale` 非 1，则这是显式消融变量，不再称为固定 Q/R 静态标定。"
        "drag、桌面反弹和门控均冻结。只有当跨 session "
        "验证与测试同时达到路线文档中的准入线，才允许进入 C++/训练同步；否则继续离线改进，"
        "不能因曲线更平滑就替换部署。",
        "",
        "当前基线的 y/z 是日志中真实部署 gate_pred；其 t 并非 MLP 输出，而是从同 tick "
        "alpha-beta `/ball/state` 再做解析传播，仅作为辅助时序对照。",
        "AEKF 已从 camera track 起点预热并重放当前部署 BallValidityGate；`raw_filter_*` 保留"
        "门控前输出，`method_gate_*` 是 actor 层输出。clean-track reset 是离线防污染边界，"
        "不等同于声称在线节点能识别任意无 stale 的位置跳变。",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def _parse_path_list(values: list[Path], split: str, physics: Physics) -> list[TraceData]:
    traces = []
    for path in values:
        print(f"[load] {split}: {path}", flush=True)
        trace = load_trace(path, split, physics)
        print(
            f"[load] {path.name}: camera={len(trace.camera)} crossings={len(trace.truth)}",
            flush=True,
        )
        traces.append(trace)
    return traces


def _validate_split_paths(split_paths: dict[str, list[Path]]) -> None:
    owner: dict[Path, str] = {}
    content_owner: dict[str, tuple[str, Path]] = {}
    for split, paths in split_paths.items():
        for original in paths:
            path = original.expanduser().resolve()
            lowered = path.name.lower()
            if "record02" in lowered and "20260810" in str(path):
                raise ValueError(
                    f"refusing known bad pre-recalibration trace in {split}: {path}"
                )
            previous = owner.get(path)
            if previous is not None:
                raise ValueError(
                    f"dataset leakage: {path} appears in both {previous} and {split}"
                )
            owner[path] = split
            if path.is_file():
                digest = _sha256_file(path)
                previous_content = content_owner.get(digest)
                if previous_content is not None:
                    previous_split, previous_path = previous_content
                    raise ValueError(
                        "dataset content leakage: "
                        f"{path} in {split} duplicates {previous_path} in {previous_split}"
                    )
                content_owner[digest] = (split, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dataset_identity(path: Path) -> dict[str, object]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256_file(resolved),
    }


def _expected_hit_plane_x(path: Path) -> float | None:
    name = path.name.lower()
    if "a1_backhand_v7_" in name:
        return V7_BACKHAND_HIT_PLANE_X
    if any(f"a1_backhand_v{version}_" in name for version in range(2, 7)):
        return LEGACY_BACKHAND_HIT_PLANE_X
    return None


def _validate_hit_plane_profiles(
    split_paths: dict[str, list[Path]], hit_plane_x: float
) -> None:
    mismatches = []
    for split, paths in split_paths.items():
        for path in paths:
            expected = _expected_hit_plane_x(path)
            if expected is not None and not math.isclose(
                hit_plane_x, expected, rel_tol=0.0, abs_tol=5.0e-6
            ):
                mismatches.append(
                    f"{split}:{path.name} expects {expected:.12f}, got {hit_plane_x:.12f}"
                )
    if mismatches:
        raise ValueError("hit-plane profile mismatch: " + "; ".join(mismatches))


def _prepare_output_dir(path: Path) -> None:
    """Refuse to overwrite a previous fit artifact directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"refusing to reuse output directory: {path}") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--validation", type=Path, action="append", required=True)
    parser.add_argument("--test", type=Path, action="append", required=True)
    parser.add_argument("--stress", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hit-plane-x", type=float, default=-1.243)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--maxiter", type=int, default=12)
    parser.add_argument("--popsize", type=int, default=6)
    parser.add_argument(
        "--polish",
        action="store_true",
        help="opt in to SciPy L-BFGS-B polishing (slow and not recommended for gated loss)",
    )
    parser.add_argument("--skip-fit", action="store_true")
    parser.add_argument("--post-event-q-vel-scale", type=float, default=1.0)
    parser.add_argument("--far-r-cov-scale", type=float, default=1.0)
    parser.add_argument("--bounce-velocity-std", type=float, default=0.8)
    args = parser.parse_args()

    _prepare_output_dir(args.output_dir)

    physics = replace(Physics(), hit_plane_x=args.hit_plane_x)
    split_paths = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
        "stress": args.stress,
    }
    _validate_split_paths(split_paths)
    _validate_hit_plane_profiles(split_paths, physics.hit_plane_x)
    traces = [
        *_parse_path_list(args.train, "train", physics),
        *_parse_path_list(args.validation, "validation", physics),
        *_parse_path_list(args.test, "test", physics),
        *_parse_path_list(args.stress, "stress", physics),
    ]
    if args.post_event_q_vel_scale <= 0.0:
        raise ValueError("--post-event-q-vel-scale must be > 0")
    if args.far_r_cov_scale <= 0.0:
        raise ValueError("--far-r-cov-scale must be > 0")
    if args.bounce_velocity_std < 0.0:
        raise ValueError("--bounce-velocity-std must be >= 0")
    initial = FilterParams(
        post_event_q_vel_scale=args.post_event_q_vel_scale,
        far_r_cov_scale=args.far_r_cov_scale,
        bounce_velocity_std=args.bounce_velocity_std,
    )
    if args.skip_fit:
        fitted = initial
        optimizer: dict[str, object] = {"method": "skipped"}
    else:
        fitted, optimizer = fit_noise_parameters(
            [trace for trace in traces if trace.split == "train"],
            initial,
            physics,
            seed=args.seed,
            maxiter=args.maxiter,
            popsize=args.popsize,
            polish=args.polish,
        )
    print(f"[fit] initial={asdict(initial)}", flush=True)
    print(f"[fit] fitted={asdict(fitted)}", flush=True)

    decision_parts = []
    for trace in traces:
        print(f"[eval] {trace.split}: {trace.path.name}", flush=True)
        decision_parts.append(
            evaluate_trace_decisions(
                trace,
                {"aekf_initial": initial, "aekf_fitted": fitted},
                physics,
            )
        )
    decisions = pd.concat(decision_parts, ignore_index=True)
    diagnostic_thresholds = DiagnosticThresholds()
    decisions = annotate_decision_ledger(decisions, diagnostic_thresholds)
    availability_diagnostics = summarize_decision_diagnostics(
        decisions, diagnostic_thresholds
    )
    engaged_decisions = decisions[decisions.gate_engaged.gt(0.5)].copy()
    diagnostics = summarize_decision_diagnostics(
        engaged_decisions, diagnostic_thresholds
    )
    predictions = bucket_decision_ledger(engaged_decisions)
    metrics = summarize_metrics(predictions)

    decisions.to_csv(args.output_dir / "decision_diagnostics.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "availability_diagnostics.json").write_text(
        json.dumps(availability_diagnostics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "a1_aekf_shadow_fit_v4",
        "metric_schema": {
            "engaged_error_and_coverage": diagnostics["schema"],
            "all_gate_availability": availability_diagnostics["schema"],
        },
        "diagnostic_thresholds": asdict(diagnostic_thresholds),
        "physics": asdict(physics),
        "initial_params": asdict(initial),
        "fitted_params": asdict(fitted),
        "adaptive_noise_contract": {
            "post_event_q_vel_scale": initial.post_event_q_vel_scale,
            "post_event_window_s": initial.post_event_window_s,
            "far_depth_threshold_m": initial.far_depth_threshold_m,
            "far_r_cov_scale": initial.far_r_cov_scale,
            "far_r_axes": ["x", "y", "z"],
            "bounce_velocity_std": initial.bounce_velocity_std,
        },
        "optimizer": optimizer,
        "time_contract": {
            "filter_dt": "camera_relative_source_local_ns",
            "policy_snapshot": "timing_1 - timing_5_ms",
            "causal_availability": "camera_relative_recv_epoch_ns <= policy_snapshot",
            "age_compensation": "propagate policy_snapshot - posterior_source_time exactly once",
            "freshness_source": "last accepted or reacquired receive/source timestamp",
            "rejected_measurement": "may coast the model but cannot refresh availability",
            "max_last_accepted_source_age_s": physics.max_source_to_tick_s,
            "camera_measurement_source_age_s": [
                physics.min_measurement_source_age_s,
                physics.max_measurement_source_age_s,
            ],
            "max_last_accepted_receive_age_s": physics.max_posterior_recv_age_s,
            "baseline_ball_state": (
                "latest /ball/state with recorder receive <= policy snapshot; "
                "coast capped at baseline_ball_coast_max_s"
            ),
        },
        "reacquisition_contract": {
            "route": "innovation-rejected measurements only; no same-frame Kalman update",
            "frames": initial.reacquire_frames,
            "max_adjacent_dt_s": initial.reacquire_max_dt_s,
            "candidate_innovation_m": initial.reacquire_innovation_m,
            "max_speed_mps": initial.reacquire_max_speed_mps,
            "failed_candidate": "restart with current rejected measurement",
            "initial_velocity_z": "interval average corrected by -0.5*g*dt at newer sample",
            "online_status": (
                "future AEKF contract only; differs from current alpha-beta bridge in "
                "state coasting, gravity-corrected initialization and drag-aware propagation"
            ),
        },
        "actor_gate_replay_contract": {
            "reference": "deploy/robots/a1_h1/src/a1_policy_bridge_cpp.cpp",
            "confirm_frames": 1,
            "coast_frames": 5,
            "vx_away": -0.50,
            "y_abs": 0.35,
            "first_bounce_x": "C++ logarithmic horizontal-drag displacement",
            "warmup": "all recorded gate ticks from camera track receive start",
            "metric_crop": "only after gate warmup, at max(track start, truth_t-0.65s)",
            "reset": "policy enable change or unavailable/stale posterior",
            "segmentation_boundary": (
                "clean camera-track reset is an offline anti-contamination contract; "
                "continuous online trace behavior must be audited separately"
            ),
            "paddle_hit": "fixed false because current C++ has no hit_seen_ setter",
        },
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
        "explicit_exclusion": "20260810 model19999 record02: pre-recalibration y extrinsic error",
        "v7_hit_plane_warning": -1.335682538695,
    }
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _plot_metrics(predictions, args.output_dir / "hitplane_mae_by_lead.png")
    _write_report_markdown(
        args.output_dir / "report.md",
        traces,
        initial,
        fitted,
        optimizer,
        metrics,
        diagnostics,
        availability_diagnostics,
    )
    print(f"[done] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
