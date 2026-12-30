#!/usr/bin/env python3
"""Train-OOF screen for conservative AEKF-residual axis/phase profiles.

The input is an existing ``aekf_hit_residual_screen`` artifact.  The script
never rereads the hundreds-of-megabytes raw robot CSVs and never touches ROS or
online code.  To prevent a subtle train leak, every train-session residual used
for profile selection is produced by refitting the declared base learner while
holding that whole session out.  Validation/test/stress/v7 are report-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from screen_aekf_hit_residual import (
    FEATURE_COLUMNS,
    _fit_mlp,
    _fit_ridge,
    fitting_rows,
    load_ledger,
)
from aekf_hit_residual import ResidualBounds


KEY_COLUMNS = ["trace", "track", "gate_seq"]
WINDOWS = {
    "050_100ms": (0.05, 0.10),
    "100_200ms": (0.10, 0.20),
    "200_300ms": (0.20, 0.30),
    "300_400ms": (0.30, 0.400000001),
    "050_400ms": (0.05, 0.400000001),
}
AXIS_PROFILES = ("A0_full", "A1_y1_z075_t05", "A2_causal_piecewise")
FILTER_PROFILES = ("F0_none", "F1_ema150_tau50", "F2_lock100", "N0_taper")


@dataclass(frozen=True)
class ScreenConfig:
    ema_enter_horizon_s: float = 0.150
    ema_tau_s: float = 0.050
    lock_enter_horizon_s: float = 0.100
    continuous_tick_max_dt_s: float = 0.030
    stale_gap_reset_s: float = 0.120


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(path: Path) -> dict[str, object]:
    path = path.resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": _sha256(path),
    }


def _source_hashes(ledger_path: Path) -> dict[str, str]:
    payload = json.loads((ledger_path.parent / "dataset_manifest.json").read_text())
    return {Path(item["path"]).name: str(item["sha256"]) for item in payload["datasets"]}


def assign_stable_ids(frame: pd.DataFrame, source_hash: dict[str, str]) -> pd.DataFrame:
    """Use immutable source SHA + track + crossing ns as the ball identity."""

    output = frame.copy()
    missing = sorted(set(output.trace.astype(str)).difference(source_hash))
    if missing:
        raise ValueError(f"missing source hashes for sessions: {missing}")
    truth_ns = np.rint(pd.to_numeric(output.truth_t, errors="coerce") * 1.0e9)
    output["session"] = output.trace.astype(str)
    output["ball_uid"] = (
        output.trace.map(source_hash).astype(str)
        + "|"
        + output.track.astype("Int64").astype(str)
        + "|"
        + pd.Series(truth_ns, index=output.index).astype("Int64").astype(str)
    )
    output["ball_id"] = output.ball_uid
    return output


def axis_scale(profile: str, base_horizon_s: np.ndarray) -> np.ndarray:
    """Return causal per-axis gains; only AEKF base horizon is consulted."""

    horizon = np.asarray(base_horizon_s, dtype=np.float64)
    if profile == "A0_full":
        return np.ones((len(horizon), 3), dtype=np.float64)
    if profile == "A1_y1_z075_t05":
        return np.tile([1.0, 0.75, 0.50], (len(horizon), 1))
    if profile != "A2_causal_piecewise":
        raise ValueError(f"unknown axis profile {profile!r}")
    scale = np.empty((len(horizon), 3), dtype=np.float64)
    near = horizon <= 0.20
    middle = (horizon > 0.20) & (horizon <= 0.30)
    far = ~(near | middle)
    scale[near] = [0.25, 1.00, 0.50]
    scale[middle] = [0.50, 1.00, 0.75]
    scale[far] = [0.75, 1.00, 1.00]
    return scale


def smooth_taper(base_horizon_s: np.ndarray) -> np.ndarray:
    """Stateless negative control: turn residual on between 350 and 150 ms."""

    horizon = np.asarray(base_horizon_s, dtype=np.float64)
    u = np.clip((0.35 - horizon) / 0.20, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def causal_reset_mask(frame: pd.DataFrame, config: ScreenConfig) -> np.ndarray:
    """Reset only on causal ledger state, never on truth track/ball identity."""

    reset = (
        pd.to_numeric(frame.gate_reset_before_tick, errors="coerce").fillna(0.0).gt(0.5)
        | pd.to_numeric(frame.current_ball_posterior, errors="coerce").fillna(0.0).le(0.5)
        | pd.to_numeric(frame.state_available, errors="coerce").fillna(0.0).le(0.5)
        | pd.to_numeric(frame.raw_filter_projection_available, errors="coerce").fillna(0.0).le(0.5)
        | pd.to_numeric(frame.last_reacquired, errors="coerce").fillna(0.0).gt(0.5)
    ).to_numpy(bool)
    # A chronological state machine still needs one explicit initialization,
    # but an arbitrary time/track/truth boundary must never masquerade as an
    # online reset.  A real stale gap is already represented by the recorded
    # state/projection availability or gate reset above.
    if len(reset):
        reset[0] = True
    return reset


def _actor_clamp(frame: pd.DataFrame, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actor = raw.copy()
    actor[:, 0] = np.clip(actor[:, 0], frame.actor_y_min, frame.actor_y_max)
    actor[:, 1] = np.clip(actor[:, 1], frame.actor_z_min, frame.actor_z_max)
    horizon = actor[:, 2] - frame.decision_t.to_numpy(float)
    clipped_horizon = np.clip(horizon, 0.02, 0.60)
    actor[:, 2] = frame.decision_t.to_numpy(float) + clipped_horizon
    saturated = np.column_stack(
        (
            np.abs(actor[:, 0] - raw[:, 0]) > 1.0e-12,
            np.abs(actor[:, 1] - raw[:, 1]) > 1.0e-12,
            np.abs(clipped_horizon - horizon) > 1.0e-12,
        )
    )
    return actor, saturated


def apply_profile(
    frame: pd.DataFrame,
    residual: np.ndarray,
    axis_profile: str,
    filter_profile: str,
    config: ScreenConfig = ScreenConfig(),
) -> pd.DataFrame:
    """Apply one bounded profile in chronological session order."""

    residual = np.asarray(residual, dtype=np.float64)
    if residual.shape != (len(frame), 3):
        raise ValueError("residual shape mismatch")
    if filter_profile not in FILTER_PROFILES:
        raise ValueError(f"unknown filter profile {filter_profile!r}")
    output_parts: list[pd.DataFrame] = []
    for _, group in frame.assign(_row=np.arange(len(frame))).groupby("session", sort=False):
        group = group.sort_values(["decision_t", "gate_seq"], kind="stable").copy()
        index = group._row.to_numpy(int)
        horizon = group.base_horizon_s.to_numpy(float)
        gain = axis_scale(axis_profile, horizon)
        if filter_profile == "N0_taper":
            gain *= smooth_taper(horizon)[:, None]
        scaled = residual[index] * gain
        base = group[["base_pred_y", "base_pred_z", "raw_filter_pred_t"]].to_numpy(float)
        physical = base + scaled
        actor, saturated = _actor_clamp(group, physical)
        delivered = actor.copy()
        reset = causal_reset_mask(group, config)
        if filter_profile in ("F1_ema150_tau50", "F2_lock100"):
            active = False
            held = np.full(3, np.nan)
            previous_horizon = math.nan
            previous_t = math.nan
            for row in range(len(group)):
                if reset[row]:
                    active = False
                    held.fill(np.nan)
                    previous_horizon = math.nan
                    previous_t = math.nan
                available = bool(group.base_available.iloc[row])
                if not available or not np.isfinite(actor[row]).all():
                    previous_horizon = horizon[row]
                    previous_t = float(group.decision_t.iloc[row])
                    continue
                threshold = (
                    config.ema_enter_horizon_s
                    if filter_profile == "F1_ema150_tau50"
                    else config.lock_enter_horizon_s
                )
                crossed = horizon[row] <= threshold and (
                    not math.isfinite(previous_horizon) or previous_horizon > threshold
                )
                if crossed and not active:
                    active = True
                    held = actor[row].copy()
                elif active and filter_profile == "F1_ema150_tau50":
                    dt = float(group.decision_t.iloc[row]) - previous_t
                    if not math.isfinite(dt) or dt <= 0.0:
                        held = actor[row].copy()
                    else:
                        alpha = 1.0 - math.exp(-dt / config.ema_tau_s)
                        held += alpha * (actor[row] - held)
                if active:
                    delivered[row] = held
                previous_horizon = horizon[row]
                previous_t = float(group.decision_t.iloc[row])
        group["physical_pred_y"] = physical[:, 0]
        group["physical_pred_z"] = physical[:, 1]
        group["physical_pred_t"] = physical[:, 2]
        group["pred_y"] = delivered[:, 0]
        group["pred_z"] = delivered[:, 1]
        group["pred_t"] = delivered[:, 2]
        group["clamp_y"] = saturated[:, 0]
        group["clamp_z"] = saturated[:, 1]
        group["clamp_t"] = saturated[:, 2]
        group["causal_reset"] = reset
        group["delivered_delta_y"] = delivered[:, 0] - base[:, 0]
        group["delivered_delta_z"] = delivered[:, 1] - base[:, 1]
        group["delivered_delta_t"] = delivered[:, 2] - base[:, 2]
        output_parts.append(group)
    output = pd.concat(output_parts, ignore_index=True).sort_values("_row")
    return output.drop(columns="_row").reset_index(drop=True)


def _weighted_quantile(values: np.ndarray, quantile: float) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.quantile(finite, quantile)) if len(finite) else math.nan


def _jump_metrics(
    frame: pd.DataFrame, lower: float, upper: float, config: ScreenConfig = ScreenConfig()
) -> dict[str, float]:
    all_jump: list[float] = []
    continuous_jump: list[float] = []
    boundary_jump: list[float] = []
    reacquire_jump: list[float] = []
    delta_jump: list[float] = []
    ball_jump: dict[str, list[float]] = {}
    for _, group in frame.groupby("session", sort=False):
        group = group.sort_values(["decision_t", "gate_seq"], kind="stable")
        dt = group.decision_t.diff().to_numpy(float)
        prediction = group[["pred_y", "pred_z"]].to_numpy(float)
        delta = group[["delivered_delta_y", "delivered_delta_z"]].to_numpy(float)
        horizon = group.base_horizon_s.to_numpy(float)
        available = group.base_available.to_numpy(bool)
        reset = group.causal_reset.to_numpy(bool)
        ball = group.ball_uid.astype(str).to_numpy()
        truth_horizon = group.true_horizon_s.to_numpy(float)
        for index in range(1, len(group)):
            if not (available[index - 1] and available[index]):
                continue
            # State filtering never consults ball_uid, but an error/jump metric
            # must not call a true new-ball target change "prediction chatter".
            if ball[index] != ball[index - 1]:
                continue
            current_in_window = lower <= truth_horizon[index] < upper
            jump = float(np.linalg.norm(prediction[index] - prediction[index - 1]))
            d_jump = float(np.linalg.norm(delta[index] - delta[index - 1]))
            if current_in_window:
                all_jump.append(jump)
                delta_jump.append(d_jump)
                ball_jump.setdefault(ball[index], []).append(jump)
            if (
                current_in_window
                and 0.0 < dt[index] <= config.continuous_tick_max_dt_s
                and not reset[index]
            ):
                continuous_jump.append(jump)
            # The explicit 100 ms edge intentionally looks at the preceding
            # full-stream tick, even though that tick is outside 50--100 ms.
            if horizon[index] <= 0.10 < horizon[index - 1]:
                boundary_jump.append(jump)
            if current_in_window and (
                reset[index] or float(group.last_reacquired.iloc[index]) > 0.5
            ):
                reacquire_jump.append(jump)
    per_ball_p95 = [_weighted_quantile(np.asarray(value), 0.95) for value in ball_jump.values()]
    return {
        "jump_all_tick_p95_m": _weighted_quantile(np.asarray(all_jump), 0.95),
        "jump_continuous_tick_p95_m": _weighted_quantile(np.asarray(continuous_jump), 0.95),
        "jump_100ms_boundary_p95_m": _weighted_quantile(np.asarray(boundary_jump), 0.95),
        "jump_reacquire_p95_m": _weighted_quantile(np.asarray(reacquire_jump), 0.95),
        "delta_jump_tick_p95_m": _weighted_quantile(np.asarray(delta_jump), 0.95),
        "per_ball_jump_p95_of_p95_m": _weighted_quantile(np.asarray(per_ball_p95), 0.95),
    }


def metric_row(frame: pd.DataFrame, window: str, lower: float, upper: float) -> dict[str, object]:
    selected = frame[
        frame.true_horizon_s.ge(lower)
        & frame.true_horizon_s.lt(upper)
        & frame.base_available
    ].copy()
    row: dict[str, object] = {
        "window": window,
        "rows": int(len(selected)),
        "balls": int(selected.ball_uid.nunique()),
        "fixed_availability_pct": 100.0 * float(frame[
            frame.true_horizon_s.ge(lower) & frame.true_horizon_s.lt(upper)
        ].base_available.mean()),
    }
    if selected.empty:
        return row
    for prefix, columns in (
        ("actor", ("pred_y", "pred_z", "pred_t")),
        ("physical_raw", ("physical_pred_y", "physical_pred_z", "physical_pred_t")),
    ):
        error = np.column_stack(
            (
                selected[columns[0]] - selected.truth_y,
                selected[columns[1]] - selected.truth_z,
                selected[columns[2]] - selected.truth_t,
            )
        )
        for axis, index in zip(("y", "z", "t"), range(3)):
            absolute = np.abs(error[:, index])
            per_ball = pd.Series(absolute, index=selected.index).groupby(selected.ball_uid).mean()
            row[f"{prefix}_{axis}_tick_abs_p95"] = _weighted_quantile(absolute, 0.95)
            row[f"{prefix}_{axis}_ball_mae_mean"] = float(per_ball.mean())
            row[f"{prefix}_{axis}_ball_window_mae_p95"] = float(per_ball.quantile(0.95))
    yz = np.hypot(selected.pred_y - selected.truth_y, selected.pred_z - selected.truth_z)
    row["actor_false_yz_ball_equal_pct"] = 100.0 * float(
        pd.Series(yz.gt(0.15).to_numpy(float), index=selected.index)
        .groupby(selected.ball_uid)
        .mean()
        .mean()
    )
    row["actor_clamp_any_pct"] = 100.0 * float(
        selected[["clamp_y", "clamp_z", "clamp_t"]].any(axis=1).mean()
    )
    # Error rows are window-cropped above, while jump pairs are formed on the
    # uninterrupted full causal stream and attributed by their newer tick.
    row.update(_jump_metrics(frame, lower, upper))
    return row


def candidate_metrics(frame: pd.DataFrame, candidate: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for fold, fold_frame in frame.groupby("fold", sort=False):
        for name, (lower, upper) in WINDOWS.items():
            rows.append({"candidate": candidate, "fold": fold, **metric_row(fold_frame, name, lower, upper)})
    return pd.DataFrame(rows)


def _model_factory(
    chosen: str, fit: pd.DataFrame, manifest: dict[str, object]
) -> tuple[object, Callable[[np.ndarray], np.ndarray]]:
    bounds = ResidualBounds(**manifest["bounds"])
    if chosen == "tiny_mlp_residual":
        scaler, model = _fit_mlp(fit, bounds, seed=20260811)
    elif chosen == "ridge_residual":
        scaler, model = _fit_ridge(fit, float(manifest["best_ridge_alpha"]), bounds)
    else:
        raise ValueError(f"unsupported residual base learner {chosen!r}")
    return scaler, model.predict


def build_train_oof(v6: pd.DataFrame, manifest: dict[str, object]) -> tuple[pd.DataFrame, dict[str, object]]:
    train_all = v6[v6.split.eq("train")].copy()
    sessions = sorted(train_all.session.unique())
    if len(sessions) < 2:
        raise ValueError("profile selection requires at least two train sessions")
    parts: list[pd.DataFrame] = []
    folds: dict[str, object] = {}
    chosen = str(manifest["chosen_by_train_loso"])
    for held_out in sessions:
        fit = fitting_rows(train_all[train_all.session.ne(held_out)])
        evaluate = train_all[train_all.session.eq(held_out)].copy()
        scaler, predictor = _model_factory(chosen, fit, manifest)
        residual = predictor(scaler.transform(evaluate.loc[:, FEATURE_COLUMNS].to_numpy(float)))
        evaluate[["residual_y", "residual_z", "residual_t"]] = residual
        evaluate["fold"] = held_out
        parts.append(evaluate)
        folds[held_out] = {
            "fit_sessions": sorted(fit.session.unique()),
            "fit_rows": int(len(fit)),
            "fit_balls": int(fit.ball_uid.nunique()),
            "held_out_rows": int(len(evaluate)),
            "held_out_balls": int(evaluate.ball_uid.nunique()),
        }
    return pd.concat(parts, ignore_index=True), folds


def _profile_frame(frame: pd.DataFrame, axis: str, phase: str) -> pd.DataFrame:
    residual = frame[["residual_y", "residual_z", "residual_t"]].to_numpy(float)
    return apply_profile(frame, residual, axis, phase)


def select_from_oof(oof: pd.DataFrame) -> tuple[str, pd.DataFrame, dict[str, object]]:
    baseline = apply_profile(oof, np.zeros((len(oof), 3)), "A0_full", "F0_none")
    baseline_metrics = candidate_metrics(baseline, "fixed_aekf")
    all_metrics = [baseline_metrics]
    selection: dict[str, object] = {}
    best: tuple[float, str] | None = None
    for axis in AXIS_PROFILES:
        for phase in FILTER_PROFILES:
            name = f"{axis}__{phase}"
            profiled = _profile_frame(oof, axis, phase)
            metrics = candidate_metrics(profiled, name)
            all_metrics.append(metrics)
            fold_scores: dict[str, object] = {}
            worst = -math.inf
            eligible = True
            for fold in sorted(oof.fold.unique()):
                trial = metrics[(metrics.fold.eq(fold)) & metrics.window.eq("100_200ms")].iloc[0]
                base = baseline_metrics[
                    (baseline_metrics.fold.eq(fold)) & baseline_metrics.window.eq("100_200ms")
                ].iloc[0]
                stability = metrics[
                    (metrics.fold.eq(fold)) & metrics.window.eq("050_100ms")
                ].iloc[0]
                base_stability = baseline_metrics[
                    (baseline_metrics.fold.eq(fold)) & baseline_metrics.window.eq("050_100ms")
                ].iloc[0]
                loss = float(
                    (
                        trial.actor_y_ball_mae_mean / 0.12
                        + trial.actor_z_ball_mae_mean / 0.18
                        + trial.actor_t_ball_mae_mean / 0.10
                    )
                    / 3.0
                )
                jump_ratio = float(stability.jump_continuous_tick_p95_m) / max(
                    float(base_stability.jump_continuous_tick_p95_m), 1.0e-6
                )
                loss += 0.10 * min(jump_ratio, 3.0)
                regressions = []
                for column, tolerance in (
                    ("actor_y_ball_mae_mean", 0.002),
                    ("actor_z_ball_mae_mean", 0.002),
                    ("actor_t_ball_mae_mean", 0.002),
                ):
                    if float(trial[column]) > float(base[column]) + tolerance:
                        regressions.append(column)
                if float(trial.actor_false_yz_ball_equal_pct) > float(base.actor_false_yz_ball_equal_pct) + 1.0e-9:
                    regressions.append("actor_false_yz_ball_equal_pct")
                if regressions:
                    eligible = False
                    loss += 10.0
                fold_scores[str(fold)] = {
                    "score": loss,
                    "primary_t_tick_abs_p95_s": float(trial.actor_t_tick_abs_p95),
                    "stability_continuous_jump_ratio_vs_fixed": jump_ratio,
                    "regressions_vs_fixed_aekf": regressions,
                }
                worst = max(worst, loss)
            selection[name] = {"eligible": eligible, "worst_fold_score": worst, "folds": fold_scores}
            if eligible and (best is None or worst < best[0]):
                best = (worst, name)
    if best is None:
        # Fail closed: keep the identity AEKF path when no residual profile is
        # non-regressive in both train-session OOF folds.
        selected = "fixed_aekf"
    else:
        selected = best[1]
    return selected, pd.concat(all_metrics, ignore_index=True), selection


def _merge_full_residual(
    full: pd.DataFrame, corrected_path: Path, chosen: str
) -> pd.DataFrame:
    columns = [*KEY_COLUMNS, "model", "delta_y", "delta_z", "delta_t"]
    corrected = pd.read_csv(corrected_path, usecols=columns, low_memory=False)
    corrected = corrected[corrected.model.eq(chosen)].drop(columns="model")
    if corrected.duplicated(KEY_COLUMNS).any():
        raise ValueError("corrected residual ledger has duplicate decision keys")
    output = full.merge(corrected, on=KEY_COLUMNS, how="left", validate="one_to_one")
    if output[["delta_y", "delta_z", "delta_t"]].isna().all(axis=1).any():
        raise ValueError("full residual ledger does not cover every causal AEKF decision")
    output = output.rename(
        columns={"delta_y": "residual_y", "delta_z": "residual_z", "delta_t": "residual_t"}
    )
    output["fold"] = output.split.astype(str)
    return output


def load_alpha_beta_reference(
    ledger_path: Path, source_hash: dict[str, str], *, posthoc: bool = False
) -> pd.DataFrame:
    """Load the deployed predictor rows only as a project-level jump reference."""

    columns = [
        "trace", "split", "track", "gate_seq", "decision_t", "truth_t",
        "truth_y", "truth_z", "true_horizon_s", "method", "pred_y", "pred_z",
        "pred_t", "available_yz", "available_t",
    ]
    frame = pd.read_csv(ledger_path, usecols=columns, low_memory=False)
    frame = frame[frame.method.eq("current_alpha_beta_mlp")].copy()
    frame = assign_stable_ids(frame, source_hash)
    if posthoc:
        if set(frame.split.unique()) != {"posthoc"}:
            raise ValueError("v7 alpha-beta reference must be posthoc-only")
        frame["split"] = "v7_posthoc"
    finite = np.isfinite(frame[["pred_y", "pred_z", "pred_t"]].to_numpy(float)).all(axis=1)
    frame["base_available"] = frame.available_yz.astype(bool) & frame.available_t.astype(bool) & finite
    frame["base_horizon_s"] = frame.pred_t - frame.decision_t
    frame["physical_pred_y"] = frame.pred_y
    frame["physical_pred_z"] = frame.pred_z
    frame["physical_pred_t"] = frame.pred_t
    frame["clamp_y"] = False
    frame["clamp_z"] = False
    frame["clamp_t"] = False
    frame["causal_reset"] = False
    frame["last_reacquired"] = 0.0
    frame["delivered_delta_y"] = 0.0
    frame["delivered_delta_z"] = 0.0
    frame["delivered_delta_t"] = 0.0
    frame["fold"] = frame.split.astype(str)
    return frame


def frozen_admission(
    metrics: pd.DataFrame, selected: str, *, alpha_available: bool
) -> tuple[str, list[str]]:
    """Post-selection admission; it never feeds candidate selection."""

    reasons: list[str] = []
    for split in ("validation", "test", "stress"):
        trial_rows = metrics[
            metrics.candidate.eq(selected) & metrics.fold.eq(split) & metrics.window.eq("100_200ms")
        ]
        base_rows = metrics[
            metrics.candidate.eq("fixed_aekf") & metrics.fold.eq(split) & metrics.window.eq("100_200ms")
        ]
        if trial_rows.empty or base_rows.empty:
            reasons.append(f"{split}: missing fixed/residual primary metrics")
            continue
        trial, base = trial_rows.iloc[0], base_rows.iloc[0]
        for column, tolerance in (
            ("actor_y_ball_mae_mean", 0.002),
            ("actor_z_ball_mae_mean", 0.002),
            ("actor_t_ball_mae_mean", 0.002),
        ):
            if float(trial[column]) > float(base[column]) + tolerance:
                reasons.append(f"{split}: {column} regressed vs fixed AEKF")
        if float(trial.actor_false_yz_ball_equal_pct) > float(base.actor_false_yz_ball_equal_pct) + 1.0e-9:
            reasons.append(f"{split}: false-yz regressed vs fixed AEKF")
        stability_trial = metrics[
            metrics.candidate.eq(selected) & metrics.fold.eq(split) & metrics.window.eq("050_100ms")
        ].iloc[0]
        stability_base = metrics[
            metrics.candidate.eq("fixed_aekf") & metrics.fold.eq(split) & metrics.window.eq("050_100ms")
        ].iloc[0]
        if float(stability_trial.jump_continuous_tick_p95_m) > float(stability_base.jump_continuous_tick_p95_m) + 1.0e-9:
            reasons.append(f"{split}: residual increment regressed continuous jump vs fixed AEKF")
        if alpha_available:
            alpha = metrics[
                metrics.candidate.eq("current_alpha_beta_mlp")
                & metrics.fold.eq(split)
                & metrics.window.eq("050_100ms")
            ]
            if alpha.empty or not math.isfinite(float(alpha.iloc[0].jump_continuous_tick_p95_m)):
                reasons.append(f"{split}: alpha-beta jump reference unavailable")
            elif float(stability_trial.jump_continuous_tick_p95_m) > 0.70 * float(alpha.iloc[0].jump_continuous_tick_p95_m):
                reasons.append(f"{split}: project-level continuous jump reduction vs alpha-beta is <30%")
    if not alpha_available:
        reasons.append("alpha-beta reference unavailable; project-level 30% jump gate is unevaluated")
    return ("GO" if not reasons else "NO-GO"), reasons


def _write_report(
    output: Path,
    selected: str,
    selection: dict[str, object],
    final_metrics: pd.DataFrame,
    admission_result: str,
    admission_reasons: list[str],
) -> None:
    lines = [
        "# AEKF residual 逐轴收缩与因果 phase-gate 筛选",
        "",
        f"Train-session OOF 选型：**`{selected}`**。",
        f"冻结后开发集准入：**{admission_result}**。",
        "",
        "选择过程只使用两个 train session 的整会话留一折；validation/test/stress/v7 均在冻结选型后才展开。",
        "`fixed_availability_pct` 仅为固定 AEKF 可用性诊断，不代表重新执行完整 actor gate。",
        "",
        "## 冻结后的 100--200 ms 结果",
        "",
        "| split | candidate | y ball-MAE cm | z ball-MAE cm | t ball-MAE ms | y tick-P95 cm | z tick-P95 cm | t tick-P95 ms | clamp % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary = final_metrics[final_metrics.window.eq("100_200ms")]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.fold} | {row.candidate} | {100*row.actor_y_ball_mae_mean:.2f} | "
            f"{100*row.actor_z_ball_mae_mean:.2f} | {1000*row.actor_t_ball_mae_mean:.1f} | "
            f"{100*row.actor_y_tick_abs_p95:.2f} | {100*row.actor_z_tick_abs_p95:.2f} | "
            f"{1000*row.actor_t_tick_abs_p95:.1f} | {row.actor_clamp_any_pct:.2f} |"
        )
    lines += [
        "",
        "## 冻结后未准入原因",
        "",
    ]
    lines += [f"- {reason}" for reason in admission_reasons] or ["- 所有预声明门槛通过。"]
    lines += [
        "",
        "## 边界",
        "",
        "- 模型输入与 phase 逻辑只使用 `base_horizon_s`、AEKF/actor-gate 因果状态和 decision time；`true_horizon_s` 只用于离线分窗与计分。",
        "- EMA/锁存状态不会按 `track`、`ball_uid`、未来 truth 或任意时间阈值重置；只使用 ledger 中的 gate reset、current-ball posterior、不可用/stale 和 reacquire。时间缺口只用于 jump 连续段划分。",
        "- 结果同时保存 physical raw 与最终 actor-clamped 指标；准入判断以 actor-clamped 输出为准。",
        "- `N0_taper` 是显式 negative control；无状态 `delta*g(h)` 可能因 `delta*Δg` 增大跳变。",
        "- 这仍是 ledger 后处理筛选；通过后还需同一连续 gate replay 和全新 final holdout，未准入前不接在线 C++。",
        "",
        "## OOF 候选摘要",
        "",
    ]
    for name, item in selection.items():
        lines.append(f"- `{name}`: eligible={item['eligible']}, worst_fold_score={item['worst_fold_score']:.6f}")
    (output / "review_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual-artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    artifact = args.residual_artifact.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    manifest_path = artifact / "dataset_manifest.json"
    corrected_path = artifact / "corrected_decision_ledger.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chosen = str(manifest["chosen_by_train_loso"])
    input_ledgers = [Path(item["path"]) for item in manifest["inputs"]]
    v6_path = next(path for path in input_ledgers if "v6" in path.parent.name)
    v7_paths = [path for path in input_ledgers if path != v6_path]
    v6 = assign_stable_ids(load_ledger(v6_path, "v6"), _source_hashes(v6_path))
    if any("v7" in trace.lower() for trace in v6.trace.unique()):
        raise ValueError("v7 data cannot enter the v6/train selection ledger")
    oof, fold_contract = build_train_oof(v6, manifest)
    selected, oof_metrics, selection = select_from_oof(oof)

    full_parts = [v6]
    alpha_parts = [load_alpha_beta_reference(v6_path, _source_hashes(v6_path))]
    for path in v7_paths:
        posthoc = assign_stable_ids(load_ledger(path, "v7_posthoc"), _source_hashes(path))
        if set(posthoc.split.unique()) != {"posthoc"}:
            raise ValueError("v7 must remain posthoc-only")
        posthoc["split"] = "v7_posthoc"
        full_parts.append(posthoc)
        alpha_parts.append(
            load_alpha_beta_reference(path, _source_hashes(path), posthoc=True)
        )
    full = pd.concat(full_parts, ignore_index=True)
    full = _merge_full_residual(full, corrected_path, chosen)
    if selected == "fixed_aekf":
        selected_frame = apply_profile(full, np.zeros((len(full), 3)), "A0_full", "F0_none")
    else:
        axis, phase = selected.split("__", 1)
        selected_frame = _profile_frame(full, axis, phase)
    fixed_frame = apply_profile(full, np.zeros((len(full), 3)), "A0_full", "F0_none")
    final_rows = []
    for candidate, frame in (("fixed_aekf", fixed_frame), (selected, selected_frame)):
        frame = frame.copy()
        frame["fold"] = frame.split.astype(str)
        final_rows.append(candidate_metrics(frame, candidate))
    alpha_reference = pd.concat(alpha_parts, ignore_index=True)
    final_rows.append(candidate_metrics(alpha_reference, "current_alpha_beta_mlp"))
    final_metrics = pd.concat(final_rows, ignore_index=True)
    admission_result, admission_reasons = frozen_admission(
        final_metrics, selected, alpha_available=True
    )

    output.mkdir(parents=True, exist_ok=False)
    oof_metrics.to_csv(output / "train_oof_candidate_metrics.csv", index=False)
    final_metrics.to_csv(output / "frozen_profile_metrics.csv", index=False)
    selected_frame[[
        "trace", "split", "track", "gate_seq", "decision_t", "ball_uid",
        "base_horizon_s", "base_available", "causal_reset", "physical_pred_y",
        "physical_pred_z", "physical_pred_t", "pred_y", "pred_z", "pred_t",
        "delivered_delta_y", "delivered_delta_z", "delivered_delta_t",
        "clamp_y", "clamp_z", "clamp_t",
    ]].to_csv(output / "selected_profile_ledger.csv", index=False)
    payload = {
        "schema": "a1_aekf_residual_phase_gate_screen_v1",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "purpose": "offline ledger screen only; no online/C++/ROS/camera/FSM/robot/cloud/training mutation",
        "base_residual_artifact": _identity(artifact / "dataset_manifest.json"),
        "base_corrected_ledger": _identity(corrected_path),
        "base_residual_model": chosen,
        "candidate_contract": {"axis": list(AXIS_PROFILES), "phase": list(FILTER_PROFILES)},
        "selection_contract": "whole-train-session OOF residual refits; minimax worst fold; no validation/test/stress/v7",
        "causal_contract": "base_horizon and recorded AEKF/gate state only; truth horizon only labels/windows/metrics",
        "fixed_availability_contract": "diagnostic only; this script does not rerun a changed actor gate",
        "folds": fold_contract,
        "selection": selection,
        "selected": selected,
        "admission": admission_result,
        "admission_reasons": admission_reasons,
        "sources": [
            _identity(Path(__file__)),
            _identity(Path(__file__).with_name("screen_aekf_hit_residual.py")),
            _identity(Path(__file__).with_name("aekf_hit_residual.py")),
        ],
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_report(
        output, selected, selection, final_metrics, admission_result, admission_reasons
    )
    print(json.dumps({"output_dir": str(output), "selected": selected, "admission": payload["admission"], "reasons": admission_reasons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
