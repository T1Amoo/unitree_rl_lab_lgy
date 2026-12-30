#!/usr/bin/env python3
"""Identify per-ball table horizontal retention from frozen real traces.

This is an offline diagnostic, not an online estimator.  Future post-bounce
frames are used only to form the effective horizontal-retention proxy label.
Every candidate feature is computed from the pre-bounce fit, and model
selection is session-blocked.
The optional posthoc split is reported but never participates in fitting,
candidate selection, or admission.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import math
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from fit_aekf_shadow import (
    LEGACY_BACKHAND_HIT_PLANE_X,
    V7_BACKHAND_HIT_PLANE_X,
    Physics,
    _dataset_identity,
    _prepare_output_dir,
    detect_causal_bounce,
    load_trace,
)
from effective_table_bounce_ode import (
    BounceFitConfig,
    fit_drag_sensitivity,
    fit_table_bounce,
)


FEATURE_COLUMNS = (
    "horizontal_speed_pre",
    "vy_fraction_pre",
    "incidence_angle_rad",
    "pred_bounce_x",
    "pred_bounce_y",
)
MODEL_BOUNDS = (0.30, 1.20)


def _physics_for_path(path: Path) -> Physics:
    if "a1_backhand_v7_" in path.name:
        return Physics(hit_plane_x=V7_BACKHAND_HIT_PLANE_X)
    if "a1_backhand_v6_" in path.name or "a1_backhand_v2_" in path.name:
        return Physics(hit_plane_x=LEGACY_BACKHAND_HIT_PLANE_X)
    raise ValueError(
        f"{path.name}: unknown policy geometry; add an explicit audited profile"
    )


def _robust_quadratic(times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a Huber quadratic and its scalar RMSE."""

    design = np.column_stack((np.ones(len(times)), times, times * times))
    initial = np.linalg.lstsq(design, values, rcond=None)[0]
    median_abs = float(np.median(np.abs(design @ initial - values)))
    f_scale = max(min(1.4826 * median_abs, 0.006), 0.002)
    fitted = least_squares(
        lambda coeff: design @ coeff - values,
        initial,
        loss="huber",
        f_scale=f_scale,
        max_nfev=200,
    ).x
    residual = design @ fitted - values
    return fitted, float(np.sqrt(np.mean(residual * residual)))


def _fit_side(frame: pd.DataFrame, bounce_t: float) -> dict[str, object] | None:
    relative_t = frame.source_s.to_numpy(float) - bounce_t
    dt = np.diff(frame.source_s.to_numpy(float))
    if (
        len(frame) < 5
        or float(np.ptp(relative_t)) < 0.080
        or np.any(dt <= 0.0)
        or np.any(dt > 0.040)
    ):
        return None
    coefficients: list[np.ndarray] = []
    scalar_rmse: list[float] = []
    for axis in ("x", "y", "z"):
        coeff, rmse = _robust_quadratic(relative_t, frame[axis].to_numpy(float))
        coefficients.append(coeff)
        scalar_rmse.append(rmse)
    coeff_matrix = np.vstack(coefficients)
    fitted = np.column_stack(
        [
            coeff[0] + coeff[1] * relative_t + coeff[2] * relative_t**2
            for coeff in coefficients
        ]
    )
    observed = frame[["x", "y", "z"]].to_numpy(float)
    vector_rmse = float(np.sqrt(np.mean(np.sum((fitted - observed) ** 2, axis=1))))
    return {
        "coefficients": coeff_matrix,
        "vector_rmse": vector_rmse,
        "axis_rmse": scalar_rmse,
        "samples": int(len(frame)),
        "span_s": float(np.ptp(relative_t)),
        "last_relative_t": float(relative_t.max()),
    }


def _state_at(coefficients: np.ndarray, relative_t: float) -> np.ndarray:
    position = (
        coefficients[:, 0]
        + coefficients[:, 1] * relative_t
        + coefficients[:, 2] * relative_t * relative_t
    )
    velocity = coefficients[:, 1] + 2.0 * coefficients[:, 2] * relative_t
    return np.r_[position, velocity]


def _horizontal_mapping(
    horizontal_pre: np.ndarray, horizontal_post: np.ndarray
) -> tuple[float, float, float]:
    """Best scalar map plus the part that a scalar cannot explain."""

    speed_pre = float(np.linalg.norm(horizontal_pre))
    speed_post = float(np.linalg.norm(horizontal_post))
    if speed_pre < 1.0e-12 or speed_post < 1.0e-12:
        return math.nan, math.nan, math.nan
    effective_ch = float(np.dot(horizontal_pre, horizontal_post)) / (speed_pre**2)
    cosine = float(np.dot(horizontal_pre, horizontal_post)) / (speed_pre * speed_post)
    turn_angle_deg = math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
    perpendicular_residual = float(
        np.linalg.norm(horizontal_post - effective_ch * horizontal_pre)
    )
    return effective_ch, turn_angle_deg, perpendicular_residual


def _causal_bounce_features(pre_fit: dict[str, object], physics: Physics) -> dict[str, float] | None:
    """Use only the pre-bounce polynomial at its latest source timestamp."""

    coefficients = np.asarray(pre_fit["coefficients"], dtype=np.float64)
    relative_t = float(pre_fit["last_relative_t"])
    state = _state_at(coefficients, relative_t)
    if not np.isfinite(state).all():
        return None
    z, vz = float(state[2]), float(state[5])
    discriminant = vz * vz + 2.0 * physics.gravity * (z - physics.table_z)
    if discriminant < 0.0:
        return None
    time_to_table = (vz + math.sqrt(discriminant)) / physics.gravity
    if not 0.0 <= time_to_table <= 0.16:
        return None
    # This is a pre-only, oracle-window proxy.  The window boundary comes from
    # an offline bounce label and drag is omitted, so the direction of bias is
    # unknown and it is not online-AEKF-prior equivalent.
    pred_x = float(state[0] + state[3] * time_to_table)
    pred_y = float(state[1] + state[4] * time_to_table)
    horizontal_speed = float(np.linalg.norm(state[3:5]))
    if horizontal_speed < 1.0e-6:
        return None
    return {
        "feature_source_relative_t": relative_t,
        "feature_time_to_table_s": time_to_table,
        "horizontal_speed_pre": horizontal_speed,
        "vy_fraction_pre": float(state[4]) / horizontal_speed,
        "incidence_angle_rad": math.atan2(-float(state[5]), horizontal_speed),
        "feature_vx_pre": float(state[3]),
        "feature_vy_pre": float(state[4]),
        "feature_vz_pre": float(state[5]),
        "pred_bounce_x": pred_x,
        "pred_bounce_y": pred_y,
    }


def extract_trace_labels(path: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    physics = _physics_for_path(path)
    trace = load_trace(path, split, physics)
    accepted: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    truth_by_track = {
        int(row.track): float(row.truth_t) for row in trace.truth.itertuples(index=False)
    }
    bounce_candidates = 0
    for track, raw_group in trace.groups.items():
        group = raw_group.sort_values("source_s").reset_index(drop=True)
        bounce = detect_causal_bounce(group, physics)
        base = {
            "path": str(path.resolve()),
            "session": path.stem,
            "split": split,
            "track": track,
            "truth_t": truth_by_track.get(track, math.nan),
            "has_strict_hit_plane_crossing": float(track in truth_by_track),
        }
        if bounce is None:
            rejected.append({**base, "reason": "no_causal_bounce"})
            continue
        bounce_candidates += 1
        bounce_t = float(bounce["bounce_source_t"])
        relative_t = group.source_s - bounce_t
        pre = group[(relative_t >= -0.160) & (relative_t <= -0.020)].copy()
        post = group[(relative_t >= 0.020) & (relative_t <= 0.180)].copy()
        pre_fit = _fit_side(pre, bounce_t)
        post_fit = _fit_side(post, bounce_t)
        if pre_fit is None or post_fit is None:
            rejected.append({**base, "reason": "insufficient_side_window"})
            continue
        ode_config = BounceFitConfig(
            gravity=physics.gravity,
            drag_k=physics.drag_k,
            rk4_max_step_s=0.004,
            min_side_samples=5,
            min_side_span_s=0.080,
            max_fit_rmse_m=0.035,
        )
        try:
            ode_fit = fit_table_bounce(
                pre.source_s.to_numpy(float),
                pre[["x", "y", "z"]].to_numpy(float),
                post.source_s.to_numpy(float),
                post[["x", "y", "z"]].to_numpy(float),
                seed_t_s=bounce_t,
                table_z_m=physics.table_z,
                config=ode_config,
            )
        except (ValueError, FloatingPointError) as exc:
            rejected.append({**base, "reason": "ode_fit_input", "detail": str(exc)})
            continue
        if not ode_fit.success:
            rejected.append(
                {
                    **base,
                    "reason": "ode_fit_quality",
                    "detail": ode_fit.message,
                    "ode_total_rmse_m": ode_fit.total_rmse_m,
                }
            )
            continue
        event_bound_slack_s = min(
            float(ode_fit.bounce_time_s - pre.source_s.max()),
            float(post.source_s.min() - ode_fit.bounce_time_s),
        )
        if event_bound_slack_s < 0.005:
            rejected.append(
                {
                    **base,
                    "reason": "ode_event_bound_slack",
                    "event_bound_slack_s": event_bound_slack_s,
                }
            )
            continue
        if not (
            physics.table_x_min <= float(ode_fit.bounce_position_m[0]) <= 0.0
            and physics.table_y_min
            <= float(ode_fit.bounce_position_m[1])
            <= physics.table_y_max
        ):
            rejected.append(
                {
                    **base,
                    "reason": "ode_contact_outside_own_table",
                    "bounce_fit_x": float(ode_fit.bounce_position_m[0]),
                    "bounce_fit_y": float(ode_fit.bounce_position_m[1]),
                }
            )
            continue
        pre_axis_rmse = np.asarray(ode_fit.pre_axis_rmse_m, dtype=float)
        post_axis_rmse = np.asarray(ode_fit.post_axis_rmse_m, dtype=float)
        axis_limits = np.asarray([0.020, 0.008, 0.012], dtype=float)
        if np.any(pre_axis_rmse > axis_limits) or np.any(post_axis_rmse > axis_limits):
            rejected.append(
                {
                    **base,
                    "reason": "ode_axis_rmse",
                    "ode_pre_axis_rmse_m": pre_axis_rmse.tolist(),
                    "ode_post_axis_rmse_m": post_axis_rmse.tolist(),
                }
            )
            continue
        pre_state = np.r_[ode_fit.bounce_position_m, ode_fit.velocity_pre_mps]
        post_state = np.r_[ode_fit.bounce_position_m, ode_fit.velocity_post_mps]
        vx_pre, vx_post = float(pre_state[3]), float(post_state[3])
        horizontal_pre = pre_state[3:5]
        horizontal_post = post_state[3:5]
        horizontal_speed_pre = float(np.linalg.norm(horizontal_pre))
        horizontal_speed_post = float(np.linalg.norm(horizontal_post))
        if not (
            horizontal_speed_pre >= 1.2
            and -8.5 <= vx_pre <= -0.8
            and -8.5 <= vx_post <= -0.3
            and float(pre_state[5]) <= -0.5
            and float(post_state[5]) >= 0.4
        ):
            rejected.append({**base, "reason": "horizontal_velocity_range"})
            continue
        effective_ch, turn_angle_deg, perpendicular_residual = _horizontal_mapping(
            horizontal_pre, horizontal_post
        )
        if not MODEL_BOUNDS[0] <= effective_ch <= MODEL_BOUNDS[1]:
            rejected.append(
                {**base, "reason": "retention_range", "effective_ch": effective_ch}
            )
            continue
        scalar_adequate = turn_angle_deg <= 10.0 and perpendicular_residual <= 0.35
        sensitivity_ch = {0.8: math.nan, 1.2: math.nan}
        drag_sensitivity_max_delta = math.nan
        if scalar_adequate:
            try:
                sensitivity = fit_drag_sensitivity(
                    pre.source_s.to_numpy(float),
                    pre[["x", "y", "z"]].to_numpy(float),
                    post.source_s.to_numpy(float),
                    post[["x", "y", "z"]].to_numpy(float),
                    seed_t_s=bounce_t,
                    table_z_m=physics.table_z,
                    config=ode_config,
                    drag_factors=(0.8, 1.2),
                )
            except (ValueError, FloatingPointError) as exc:
                rejected.append(
                    {**base, "reason": "drag_sensitivity_input", "detail": str(exc)}
                )
                continue
            if not all(result.success for result in sensitivity.values()):
                rejected.append({**base, "reason": "drag_sensitivity_fit"})
                continue
            sensitivity_ch = {
                factor: _horizontal_mapping(
                    result.velocity_pre_mps[:2], result.velocity_post_mps[:2]
                )[0]
                for factor, result in sensitivity.items()
            }
            drag_sensitivity_max_delta = max(
                abs(value - effective_ch) for value in sensitivity_ch.values()
            )
            if drag_sensitivity_max_delta > 0.030:
                rejected.append(
                    {
                        **base,
                        "reason": "drag_sensitivity_ch",
                        "effective_ch": effective_ch,
                        "drag_sensitivity_max_delta": drag_sensitivity_max_delta,
                    }
                )
                continue
        features = _causal_bounce_features(pre_fit, physics)
        if features is None:
            rejected.append({**base, "reason": "causal_feature_projection"})
            continue
        accepted.append(
            {
                **base,
                **features,
                "bounce_detect_t": float(bounce["bounce_detect_t"]),
                "bounce_seed_source_t": bounce_t,
                "bounce_source_t": float(ode_fit.bounce_time_s),
                "bounce_refinement_s": float(ode_fit.bounce_time_s - bounce_t),
                "bounce_fit_x": float(ode_fit.bounce_position_m[0]),
                "bounce_fit_y": float(ode_fit.bounce_position_m[1]),
                "bounce_fit_z": float(ode_fit.bounce_position_m[2]),
                "position_discontinuity_m": float(
                    ode_fit.position_discontinuity_m
                ),
                "event_bound_slack_s": event_bound_slack_s,
                "detected_bounce_x": float(bounce["bounce_x"]),
                "detected_bounce_y": float(bounce["bounce_y"]),
                "vx_pre_at_bounce": vx_pre,
                "vx_post_at_bounce": vx_post,
                "vy_pre_at_bounce": float(pre_state[4]),
                "vz_pre_at_bounce": float(pre_state[5]),
                "vy_post_at_bounce": float(post_state[4]),
                "vz_post_at_bounce": float(post_state[5]),
                "effective_ch": effective_ch,
                "cx_diagnostic": vx_post / vx_pre,
                "drag_k": physics.drag_k,
                "effective_ch_drag_k_x0p8": float(sensitivity_ch[0.8]),
                "effective_ch_drag_k_x1p2": float(sensitivity_ch[1.2]),
                "drag_sensitivity_max_delta": drag_sensitivity_max_delta,
                "horizontal_speed_pre_at_bounce": horizontal_speed_pre,
                "horizontal_speed_post_at_bounce": horizontal_speed_post,
                "turn_angle_deg": turn_angle_deg,
                "perpendicular_residual_mps": perpendicular_residual,
                "scalar_adequate": float(scalar_adequate),
                "pre_samples": int(pre_fit["samples"]),
                "post_samples": int(post_fit["samples"]),
                "pre_span_s": float(pre_fit["span_s"]),
                "post_span_s": float(post_fit["span_s"]),
                "feature_pre_quadratic_rmse_m": float(pre_fit["vector_rmse"]),
                "ode_pre_rmse_m": float(ode_fit.pre_rmse_m),
                "ode_post_rmse_m": float(ode_fit.post_rmse_m),
                "ode_total_rmse_m": float(ode_fit.total_rmse_m),
                "ode_pre_fit_rmse_x_m": float(pre_axis_rmse[0]),
                "ode_pre_fit_rmse_y_m": float(pre_axis_rmse[1]),
                "ode_pre_fit_rmse_z_m": float(pre_axis_rmse[2]),
                "ode_post_fit_rmse_x_m": float(post_axis_rmse[0]),
                "ode_post_fit_rmse_y_m": float(post_axis_rmse[1]),
                "ode_post_fit_rmse_z_m": float(post_axis_rmse[2]),
                "ode_nfev": int(ode_fit.nfev),
            }
        )
    identity = {
        **_dataset_identity(path),
        "split": split,
        "policy_hit_plane_x": physics.hit_plane_x,
        "camera_tracks": int(len(trace.groups)),
        "bounce_candidates": int(bounce_candidates),
        "strict_crossings": int(len(trace.truth)),
        "accepted_labels": int(len(accepted)),
        "scalar_adequate_labels": int(
            sum(float(item["scalar_adequate"]) > 0.5 for item in accepted)
        ),
        "rejected_labels": int(len(rejected)),
    }
    return pd.DataFrame(accepted), pd.DataFrame(rejected), identity


def _extract_job(
    job: tuple[Path, str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    path, split = job
    return extract_trace_labels(path, split)


def _fit_scaler(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = frame[list(FEATURE_COLUMNS)].to_numpy(float)
    center = np.median(values, axis=0)
    q25, q75 = np.percentile(values, [25.0, 75.0], axis=0)
    scale = q75 - q25
    scale[scale < 1.0e-6] = 1.0
    return center, scale


def _design(frame: pd.DataFrame, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    normalized = (frame[list(FEATURE_COLUMNS)].to_numpy(float) - center) / scale
    return np.column_stack((np.ones(len(frame)), normalized))


def _fit_ridge(frame: pd.DataFrame, alpha: float, *, robust: bool) -> dict[str, object]:
    center, scale = _fit_scaler(frame)
    design = _design(frame, center, scale)
    target = frame.effective_ch.to_numpy(float)
    penalty = np.diag([0.0, *([alpha] * len(FEATURE_COLUMNS))])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    if robust:
        for _ in range(30):
            residual = design @ coefficients - target
            sigma = max(1.4826 * float(np.median(np.abs(residual))), 1.0e-3)
            cutoff = 1.345 * sigma
            weight = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1.0e-12))
            weighted = design * np.sqrt(weight)[:, None]
            weighted_target = target * np.sqrt(weight)
            updated = np.linalg.solve(
                weighted.T @ weighted + penalty, weighted.T @ weighted_target
            )
            if float(np.linalg.norm(updated - coefficients)) < 1.0e-9:
                coefficients = updated
                break
            coefficients = updated
    return {
        "center": center,
        "scale": scale,
        "coefficients": coefficients,
        "alpha": alpha,
        "robust": robust,
    }


def _predict(model: dict[str, object], frame: pd.DataFrame) -> np.ndarray:
    design = _design(
        frame,
        np.asarray(model["center"], dtype=float),
        np.asarray(model["scale"], dtype=float),
    )
    raw = design @ np.asarray(model["coefficients"], dtype=float)
    return np.clip(raw, *MODEL_BOUNDS)


def _predict_raw(model: dict[str, object], frame: pd.DataFrame) -> np.ndarray:
    design = _design(
        frame,
        np.asarray(model["center"], dtype=float),
        np.asarray(model["scale"], dtype=float),
    )
    return design @ np.asarray(model["coefficients"], dtype=float)


def _metric_rows(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    model_name: str,
    evaluation: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for session, group in frame.assign(prediction=prediction).groupby("session", sort=True):
        residual = group.prediction.to_numpy(float) - group.effective_ch.to_numpy(float)
        target = group.effective_ch.to_numpy(float)
        prediction_values = group.prediction.to_numpy(float)
        target_variance = float(np.sum((target - np.mean(target)) ** 2))
        r2 = (
            1.0 - float(np.sum(residual * residual)) / target_variance
            if target_variance > 1.0e-12
            else math.nan
        )
        correlation = (
            float(spearmanr(target, prediction_values).statistic)
            if len(group) >= 3
            and np.ptp(target) > 1.0e-12
            and np.ptp(prediction_values) > 1.0e-12
            else math.nan
        )
        rows.append(
            {
                "evaluation": evaluation,
                "split": str(group.split.iloc[0]),
                "session": session,
                "model": model_name,
                "n": int(len(group)),
                "mae": float(np.mean(np.abs(residual))),
                "rmse": float(np.sqrt(np.mean(residual * residual))),
                "bias": float(np.mean(residual)),
                "p90_absolute_error": float(np.percentile(np.abs(residual), 90.0)),
                "r2": r2,
                "spearman": correlation,
            }
        )
    return rows


def _constant_prediction(train: pd.DataFrame, evaluation: pd.DataFrame) -> np.ndarray:
    return np.full(len(evaluation), float(train.effective_ch.median()))


def _model_specs() -> dict[str, tuple[float, bool]]:
    return {
        "ridge_alpha0p1": (0.1, False),
        "ridge_alpha1": (1.0, False),
        "ridge_alpha10": (10.0, False),
        "huber_ridge_alpha1": (1.0, True),
        "huber_ridge_alpha10": (10.0, True),
    }


def evaluate_predictability(labels: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    eligible = labels[labels.scalar_adequate.gt(0.5)].reset_index(drop=True)
    train = eligible[eligible.split.eq("train")].reset_index(drop=True)
    validation = eligible[eligible.split.eq("validation")].reset_index(drop=True)
    if train.session.nunique() < 2:
        raise ValueError("predictability screen requires at least two train sessions")
    if validation.empty:
        raise ValueError("predictability screen requires a development validation split")

    rows: list[dict[str, object]] = []
    fold_summary: list[dict[str, object]] = []
    for held_session in sorted(train.session.unique()):
        fit = train[train.session.ne(held_session)].reset_index(drop=True)
        held = train[train.session.eq(held_session)].reset_index(drop=True)
        constant = _constant_prediction(fit, held)
        rows.extend(_metric_rows(held, constant, "constant_median", "train_loso"))
        baseline_mae = float(
            np.mean(np.abs(constant - held.effective_ch.to_numpy(float)))
        )
        for name, (alpha, robust) in _model_specs().items():
            model = _fit_ridge(fit, alpha, robust=robust)
            prediction = _predict(model, held)
            rows.extend(_metric_rows(held, prediction, name, "train_loso"))
            mae = float(
                np.mean(np.abs(prediction - held.effective_ch.to_numpy(float)))
            )
            fold_summary.append(
                {
                    "held_session": held_session,
                    "model": name,
                    "baseline_mae": baseline_mae,
                    "model_mae": mae,
                    "improvement_fraction": (
                        (baseline_mae - mae) / baseline_mae
                        if baseline_mae > 1.0e-12
                        else math.nan
                    ),
                }
            )

    fold_frame = pd.DataFrame(fold_summary)
    selected = (
        fold_frame.groupby("model", as_index=False)
        .agg(
            minimum_loso_improvement=("improvement_fraction", "min"),
            mean_loso_improvement=("improvement_fraction", "mean"),
        )
        .sort_values(
            ["minimum_loso_improvement", "mean_loso_improvement", "model"],
            ascending=[False, False, True],
        )
        .iloc[0]
    )
    selected_name = str(selected.model)

    constant = _constant_prediction(train, validation)
    rows.extend(_metric_rows(validation, constant, "constant_median", "validation"))
    validation_target = validation.effective_ch.to_numpy(float)
    baseline_validation_error = np.abs(constant - validation_target)
    baseline_validation_mae = float(np.mean(baseline_validation_error))
    baseline_validation_p90 = float(np.percentile(baseline_validation_error, 90.0))
    fitted_models: dict[str, dict[str, object]] = {}
    validation_summary: list[dict[str, object]] = []
    for name, (alpha, robust) in _model_specs().items():
        model = _fit_ridge(train, alpha, robust=robust)
        fitted_models[name] = model
        prediction = _predict(model, validation)
        raw_prediction = _predict_raw(model, validation)
        rows.extend(_metric_rows(validation, prediction, name, "validation"))
        error = np.abs(prediction - validation_target)
        mae = float(np.mean(error))
        p90 = float(np.percentile(error, 90.0))
        target_variance = float(np.sum((validation_target - np.mean(validation_target)) ** 2))
        r2 = (
            1.0
            - float(np.sum((prediction - validation_target) ** 2)) / target_variance
            if target_variance > 1.0e-12
            else math.nan
        )
        correlation = (
            float(spearmanr(validation_target, prediction).statistic)
            if len(validation) >= 3 and np.ptp(prediction) > 1.0e-12
            else math.nan
        )
        validation_summary.append(
            {
                "model": name,
                "baseline_mae": baseline_validation_mae,
                "model_mae": mae,
                "improvement_fraction": (
                    (baseline_validation_mae - mae) / baseline_validation_mae
                    if baseline_validation_mae > 1.0e-12
                    else math.nan
                ),
                "baseline_p90_absolute_error": baseline_validation_p90,
                "model_p90_absolute_error": p90,
                "p90_improvement_fraction": (
                    (baseline_validation_p90 - p90) / baseline_validation_p90
                    if baseline_validation_p90 > 1.0e-12
                    else math.nan
                ),
                "r2": r2,
                "spearman": correlation,
                "clip_rate": float(
                    np.mean(
                        (raw_prediction < MODEL_BOUNDS[0])
                        | (raw_prediction > MODEL_BOUNDS[1])
                    )
                ),
            }
        )

    for split in ("train", "validation", "posthoc"):
        current = eligible[eligible.split.eq(split)].reset_index(drop=True)
        if current.empty:
            continue
        rows.extend(
            _metric_rows(
                current,
                _constant_prediction(train, current),
                "constant_median",
                "frozen_full_train",
            )
        )
        for name, model in fitted_models.items():
            rows.extend(
                _metric_rows(
                    current,
                    _predict(model, current),
                    name,
                    "frozen_full_train",
                )
            )

    selected_folds = fold_frame[fold_frame.model.eq(selected_name)]
    selected_validation = next(
        item for item in validation_summary if item["model"] == selected_name
    )
    sample_gate = {
        "train_scalar_suitable_ode_label": int(len(train)),
        "train_sessions": int(train.session.nunique()),
        "validation_scalar_suitable_ode_label": int(len(validation)),
        "validation_sessions": int(validation.session.nunique()),
        "required_train_scalar_suitable": 100,
        "required_train_sessions": 3,
        "required_validation_scalar_suitable": 30,
        "required_validation_sessions": 2,
    }
    sample_gate_pass = bool(
        sample_gate["train_scalar_suitable_ode_label"]
        >= sample_gate["required_train_scalar_suitable"]
        and sample_gate["train_sessions"] >= sample_gate["required_train_sessions"]
        and sample_gate["validation_scalar_suitable_ode_label"]
        >= sample_gate["required_validation_scalar_suitable"]
        and sample_gate["validation_sessions"]
        >= sample_gate["required_validation_sessions"]
    )
    deterministic_screen_pass = bool(
        sample_gate_pass
        and selected_folds.improvement_fraction.ge(0.15).all()
        and float(selected_validation["improvement_fraction"]) >= 0.15
        and float(selected_validation["p90_improvement_fraction"]) >= 0.10
        and float(selected_validation["r2"]) >= 0.15
        and float(selected_validation["spearman"]) >= 0.35
    )
    model = fitted_models[selected_name]
    overall_blockers = [
        "ODE labels do not yet have leave-one-frame-out/bootstrap uncertainty gates",
        "pre-only oracle window is not online AEKF-prior-equivalent",
        "per-ball model has not passed frozen downstream AEKF replay",
    ]
    if not sample_gate_pass:
        overall_blockers.append(
            "current dataset does not meet positive-GO sample/session minimums"
        )
    summary = {
        "selection_uses": "train leave-one-session-out only",
        "validation_uses": (
            "development validation only; previously used by other AEKF screens and "
            "not a fresh final holdout"
        ),
        "posthoc_uses": "report only; excluded from selection and admission",
        "constant_train_median": float(train.effective_ch.median()),
        "selected_model": selected_name,
        "selected_minimum_loso_improvement_fraction": float(
            selected.minimum_loso_improvement
        ),
        "selected_mean_loso_improvement_fraction": float(
            selected.mean_loso_improvement
        ),
        "selected_loso": selected_folds.to_dict(orient="records"),
        "selected_validation": selected_validation,
        "sample_gate": sample_gate,
        "sample_gate_pass": sample_gate_pass,
        "label_contract": (
            "shared-contact joint ODE at fixed gravity/drag with k +/-20% sensitivity; "
            "no leave-one-frame-out/bootstrap uncertainty gate yet"
        ),
        "online_feature_equivalence": (
            "offline pre-only oracle-window proxy; bias direction unknown and not an "
            "online AEKF-prior replay"
        ),
        "admission_rule": (
            ">=15% MAE improvement on every train-session LOSO fold and validation, "
            "validation P90 >=10%, R2 >=0.15, Spearman >=0.35, plus sample gates"
        ),
        "deterministic_screen_pass": deterministic_screen_pass,
        "label_predictability_pass": False,
        "label_predictability_blocker": (
            "leave-one-frame-out/bootstrap label uncertainty and session-cluster model "
            "bootstrap are not implemented yet"
        ),
        "downstream_frozen_aekf_replay_pass": False,
        "overall_admitted": False,
        "overall_blockers": overall_blockers,
        "frozen_model": {
            "feature_columns": list(FEATURE_COLUMNS),
            "bounds": list(MODEL_BOUNDS),
            "center": np.asarray(model["center"]).tolist(),
            "scale": np.asarray(model["scale"]).tolist(),
            "coefficients": np.asarray(model["coefficients"]).tolist(),
            "alpha": float(model["alpha"]),
            "robust": bool(model["robust"]),
        },
    }
    return pd.DataFrame(rows), summary


def _distribution(frame: pd.DataFrame) -> dict[str, object]:
    if frame.empty:
        return {"n": 0}
    values = frame.effective_ch.to_numpy(float)
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p05": float(np.percentile(values, 5.0)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
    }


def _report(
    labels: pd.DataFrame,
    metrics: pd.DataFrame,
    summary: dict[str, object],
    datasets: list[dict[str, object]],
) -> str:
    lines = [
        "# AEKF 桌面水平保留系数离线辨识",
        "",
        f"结论：**{'PASS' if summary['overall_admitted'] else 'FEASIBILITY NO-GO'}**。当前低容量碰前状态模型不能稳定预测逐球 `C_h`。",
        "",
        "## 数据与标签",
        "",
        "`C_h=(v_h^-·v_h^+)/||v_h^-||²` 由共享接触点、固定重力和二次空阻的联合 ODE 拟合得到；",
        "标签允许看反弹后帧，但模型特征只取反弹前 proxy。`posthoc` 从不参与选型或准入。",
        "只有转向角不超过 10 度且标量映射垂直残差不超过 0.35 m/s 的 scalar-suitable ODE 标签进入回归。",
        "标签已升级为固定重力/空阻、共享接触点的联合 ODE 拟合；但逐帧留一与 bootstrap",
        "不确定度尚未完成，碰前特征也还不是在线 AEKF prior 重放，因此代码硬锁 overall NO-GO。",
        "",
        "| split | session | bounce candidate | strict crossing | ODE label | scalar-suitable | median | P05--P95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        current = labels[
            (labels.path.eq(dataset["path"])) & (labels.split.eq(dataset["split"]))
        ]
        tier_a = current[current.scalar_adequate.gt(0.5)]
        dist = _distribution(tier_a)
        if dist["n"]:
            interval = f"{dist['p05']:.3f}--{dist['p95']:.3f}"
            median = f"{dist['median']:.3f}"
        else:
            interval = "n/a"
            median = "n/a"
        lines.append(
            f"| {dataset['split']} | {Path(dataset['path']).stem} | "
            f"{dataset['bounce_candidates']} | {dataset['strict_crossings']} | {len(current)} | "
            f"{dist['n']} | {median} | {interval} |"
        )

    train_datasets = [item for item in datasets if item["split"] == "train"]
    train_candidates = sum(int(item["bounce_candidates"]) for item in train_datasets)
    train_quality = sum(int(item["accepted_labels"]) for item in train_datasets)
    train_scalar = sum(int(item["scalar_adequate_labels"]) for item in train_datasets)
    scalar_sensitivity = labels[
        labels.scalar_adequate.gt(0.5) & labels.drag_sensitivity_max_delta.notna()
    ].drag_sensitivity_max_delta.to_numpy(float)
    lines.extend(
        [
            "",
            "以上分布存在明确质量条件：旧 train 的 "
            f"{train_candidates} 个 bounce candidates 中，只有 {train_quality} 个 "
            f"({100.0 * train_quality / train_candidates:.1f}%) 通过 ODE 质量门，"
            f"其中 {train_scalar} 个 ({100.0 * train_scalar / train_candidates:.1f}%) "
            "适合单标量表示。因此中位数是 clean scalar 子集的条件代理，不是总体材料系数。",
            (
                "scalar-suitable 标签在 `k_drag×{0.8,1.2}` 下的 "
                f"|ΔC_h| 中位/P95 为 {np.median(scalar_sensitivity):.4f}/"
                f"{np.percentile(scalar_sensitivity, 95.0):.4f}。"
                if len(scalar_sensitivity)
                else "没有可用的 drag sensitivity 标签。"
            ),
        ]
    )

    selected = str(summary["selected_model"])
    lines.extend(
        [
            "",
            "## 会话隔离预测结果",
            "",
            f"候选只按 train 的 leave-one-session-out 选择，得到 `{selected}`。",
            "准入要求每个 train 留出会话和 validation 都比训练集常数中位数至少改善 15%。",
            "这里的 validation 已用于先前 AEKF 开发诊断，不是全新的 final holdout；本轮只能做 NO-GO 筛查。",
            "",
            "| evaluation | session | model | n | MAE | bias |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    show = metrics[
        metrics.model.isin(["constant_median", selected])
        & metrics.evaluation.isin(["train_loso", "validation"])
    ]
    for row in show.itertuples(index=False):
        lines.append(
            f"| {row.evaluation} | {row.session} | {row.model} | {row.n} | "
            f"{row.mae:.4f} | {row.bias:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## 工程解释",
            "",
            "`bounce_ch=0.65` 是当前 AEKF 的**有效补偿量**，同时吸收了碰前速度估计偏差、",
            "桌面反弹模型误差和未建模旋转；它不是从相机直接辨识出的真实桌面物理系数。",
            "真实轨迹标签的中位水平保留更高，因此不能把 0.65 直接同步为 Isaac/PhysX 的",
            "桌面材料参数。低容量回归未过会话外推门槛，下一步应保留常数候选并转向",
            "2--3 模式 IMM/混合协方差；在新会话冻结验收通过前，C++、训练和部署均不改。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--validation", type=Path, action="append", default=[])
    parser.add_argument("--posthoc", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if len(args.train) < 2 or not args.validation:
        raise ValueError("require >=2 train sessions and >=1 validation session")
    if not 1 <= args.workers <= 4:
        raise ValueError("--workers must be in [1, 4]")
    all_paths = [*args.train, *args.validation, *args.posthoc]
    resolved = [path.resolve() for path in all_paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("a trace may appear in exactly one split")
    missing = [str(path) for path in all_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing datasets: {missing}")
    known_bad = [str(path) for path in all_paths if "record02" in path.name]
    if known_bad:
        raise ValueError(f"known camera-y-offset recording is excluded: {known_bad}")

    label_parts: list[pd.DataFrame] = []
    rejected_parts: list[pd.DataFrame] = []
    datasets: list[dict[str, object]] = []
    jobs = [
        (path, split)
        for split, paths in (
            ("train", args.train),
            ("validation", args.validation),
            ("posthoc", args.posthoc),
        )
        for path in paths
    ]
    for path, split in jobs:
        print(f"[extract] {split}: {path.name}", flush=True)
    if args.workers == 1:
        extracted = map(_extract_job, jobs)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)))
        extracted = executor.map(_extract_job, jobs)
    try:
        for labels, rejected, identity in extracted:
            label_parts.append(labels)
            rejected_parts.append(rejected)
            datasets.append(identity)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    hashes = [str(item["sha256"]) for item in datasets]
    if len(set(hashes)) != len(hashes):
        raise ValueError("dataset content hash appears in more than one split")

    labels = pd.concat(label_parts, ignore_index=True)
    rejected = pd.concat(rejected_parts, ignore_index=True)
    model_metrics, model_summary = evaluate_predictability(labels)
    distribution = {
        split: {
            "ode_quality_label": _distribution(labels[labels.split.eq(split)]),
            "scalar_suitable_ode_label": _distribution(
                labels[labels.split.eq(split) & labels.scalar_adequate.gt(0.5)]
            ),
        }
        for split in ("train", "validation", "posthoc")
    }

    _prepare_output_dir(args.output_dir)
    labels.to_csv(args.output_dir / "effective_ch_labels.csv", index=False)
    rejected.to_csv(args.output_dir / "rejected_labels.csv", index=False)
    model_metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    metrics = {
        "distribution": distribution,
        "predictability": model_summary,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema": "a1_effective_table_bounce_ode_feasibility_v2",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "generator_argv": list(sys.argv),
        "generator_python": sys.version,
        "generator_workers": int(args.workers),
        "purpose": "offline ODE label and predictability feasibility; overall admission hard-disabled",
        "quality_contract": {
            "pre_window_s": [-0.160, -0.020],
            "post_window_s": [0.020, 0.180],
            "minimum_samples_per_side": 5,
            "minimum_span_per_side_s": 0.080,
            "maximum_axis_fit_rmse_m": {"x": 0.020, "y": 0.008, "z": 0.012},
            "vx_pre_range_mps": [-8.5, -0.8],
            "vx_post_range_mps": [-8.5, -0.3],
            "maximum_source_dt_s": 0.040,
            "minimum_event_bound_slack_s": 0.005,
            "contact_position": "shared by construction; z fixed to table_z=0.78 m",
            "contact_xy_bounds_m": {
                "x": [Physics().table_x_min, 0.0],
                "y": [Physics().table_y_min, Physics().table_y_max],
            },
            "fixed_free_flight": {
                "gravity_mps2": 9.81,
                "quadratic_drag_k": 0.09910893224020435,
                "rk4_max_step_s": 0.004,
            },
            "maximum_total_ode_rmse_m": 0.035,
            "drag_sensitivity_factors": [0.8, 1.2],
            "maximum_effective_ch_drag_sensitivity": 0.030,
            "effective_ch_range": list(MODEL_BOUNDS),
            "scalar_adequacy": {
                "maximum_turn_angle_deg": 10.0,
                "maximum_perpendicular_residual_mps": 0.35,
            },
        },
        "feature_contract": {
            "columns": list(FEATURE_COLUMNS),
            "causality": (
                "pre-only oracle-window proxy; not online AEKF-prior-equivalent"
            ),
            "label": (
                "future post-bounce frames form effective_ch=(vh_pre dot vh_post)/"
                "||vh_pre||^2 from shared-contact fixed-drag joint ODE velocities"
            ),
        },
        "split_contract": {
            "train": "fit and session-blocked candidate selection",
            "validation": (
                "development diagnostic; previously used by other AEKF screens and not "
                "a fresh final holdout"
            ),
            "posthoc": "report only; never selection or admission",
        },
        "physics_profiles": {
            "legacy_hit_plane_x": LEGACY_BACKHAND_HIT_PLANE_X,
            "v7_hit_plane_x": V7_BACKHAND_HIT_PLANE_X,
            "common": asdict(Physics()),
        },
        "tool_sources": [
            _dataset_identity(Path(__file__).resolve()),
            _dataset_identity(
                Path(__file__).with_name("effective_table_bounce_ode.py").resolve()
            ),
        ],
        "datasets": datasets,
    }
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "report.md").write_text(
        _report(labels, model_metrics, model_summary, datasets), encoding="utf-8"
    )
    print(f"[done] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
