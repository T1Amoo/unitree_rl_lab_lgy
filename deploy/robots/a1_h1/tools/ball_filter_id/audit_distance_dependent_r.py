#!/usr/bin/env python3
"""Audit whether the recorded ball tracks identify a distance-dependent R.

This is an offline *feasibility* tool, not an online filter implementation.
The current recorder contains one stereo position stream and no independent
per-frame ball-position truth.  Consequently, a local leave-one-out smoother
can expose high-frequency repeatability versus camera distance, but it cannot
uniquely separate camera measurement noise from unmodelled ball dynamics.

The tool therefore always keeps two conclusions separate:

* ``proxy_candidate``: continuous, monotone, axis-specific curves estimated
  from local high-frequency residuals for a later offline A/B; and
* ``measurement_r_deployment_go``: false unless an independent reference is
  actually present.  Current A1 CSVs have no such reference, so they must not
  be presented as a calibrated physical camera covariance.

Session paths are split before any curve is fitted.  Validation/test/posthoc
never affect the candidate knots or constant baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from fit_aekf_shadow import _dataset_identity, _prepare_output_dir, _validate_split_paths


GAUSSIAN_MEDIAN_ABS = 0.6744897501960817
AXES = ("x", "y", "z")


@dataclass(frozen=True)
class DetrenderSpec:
    name: str
    degree: int
    half_window: int


@dataclass(frozen=True)
class AuditConfig:
    table_z: float = 0.78
    max_gap_s: float = 0.040
    track_gap_s: float = 0.25
    track_jump_m: float = 0.35
    bounce_guard_s: float = 0.10
    bounce_z_margin_m: float = 0.07
    min_incoming_speed_mps: float = 0.50
    max_speed_mps: float = 10.0
    hit_plane_margin_m: float = 0.03
    min_rows_per_bin: int = 40
    bins: int = 6
    min_train_sessions: int = 3
    min_validation_sessions: int = 2
    min_train_rows: int = 600
    min_validation_rows: int = 150
    max_profile_log_rmse: float = math.log(1.35)
    max_validation_axis_nll_regression: float = 0.02
    min_validation_aggregate_nll_gain: float = 0.01


DEFAULT_DETRENDERS = (
    DetrenderSpec("quadratic_w4", degree=2, half_window=4),
    DetrenderSpec("cubic_w5", degree=3, half_window=5),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hit_plane_for_path(path: Path) -> float:
    name = path.name.lower()
    if "a1_backhand_v7_" in name:
        return -1.335682538695
    return -1.243


def _camera_columns(header: set[str]) -> dict[str, str]:
    columns = {
        "seq": "camera_relative_seq",
        "recv": "camera_relative_recv_epoch_ns",
        "source": "camera_relative_source_local_ns",
        "x": "camera_relative_x",
        "y": "camera_relative_y",
        "z": "camera_relative_z",
    }
    missing = [column for column in columns.values() if column not in header]
    if missing:
        raise ValueError(f"missing relative-time camera contract: {missing}")
    return columns


def load_camera_track(
    path: Path,
    split: str,
    fallback_camera_world: tuple[float, float, float] | None,
    config: AuditConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Read unique camera frames and attach a world-position distance.

    ``camera_relative_*`` is table-relative world position except for the
    deployment's historical +0.76 m z offset, which is applied exactly once.
    If per-frame camera pose is unavailable, an explicitly supplied frozen
    fallback may be used for a diagnostic proxy; its provenance is retained
    and blocks a strict deployment admission.
    """

    path = path.expanduser().resolve()
    header = set(pd.read_csv(path, nrows=0).columns)
    camera = _camera_columns(header)
    pose_columns = {
        "pose_seq": "camera_pose_world_seq",
        "pose_x": "camera_pose_world_x",
        "pose_y": "camera_pose_world_y",
        "pose_z": "camera_pose_world_z",
    }
    has_logged_pose = all(column in header for column in pose_columns.values())
    usecols = list(camera.values())
    if has_logged_pose:
        usecols.extend(pose_columns.values())
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)
    seq = pd.to_numeric(raw[camera["seq"]], errors="coerce").fillna(0)
    fresh = seq.gt(0) & seq.ne(seq.shift())
    frame = raw.loc[fresh, usecols].copy()
    rename = {value: key for key, value in camera.items()}
    rename.update({value: key for key, value in pose_columns.items()})
    frame = frame.rename(columns=rename)
    numeric = ["seq", "recv", "source", "x", "y", "z"]
    if has_logged_pose:
        numeric.extend(pose_columns.keys())
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["seq", "recv", "source", "x", "y", "z"])
    frame["recv_s"] = frame.recv / 1.0e9
    frame["source_s"] = frame.source / 1.0e9
    frame["z"] += 0.76

    if has_logged_pose:
        complete = frame[["pose_x", "pose_y", "pose_z"]].notna().all(axis=1)
        logged_fraction = float(complete.mean()) if len(frame) else 0.0
        if logged_fraction >= 0.95:
            pose = frame[["pose_x", "pose_y", "pose_z"]].to_numpy(float)
            pose_source = "logged_camera_pose_world"
        elif fallback_camera_world is not None:
            pose = np.tile(np.asarray(fallback_camera_world, dtype=float), (len(frame), 1))
            pose_source = "explicit_fallback_incomplete_logged_pose"
        else:
            raise ValueError(
                f"{path.name}: only {logged_fraction:.1%} camera poses and no fallback"
            )
    elif fallback_camera_world is not None:
        pose = np.tile(np.asarray(fallback_camera_world, dtype=float), (len(frame), 1))
        pose_source = "explicit_fallback_no_logged_pose"
        logged_fraction = 0.0
    else:
        raise ValueError(
            f"{path.name}: camera pose is absent; provide --fallback-camera-world "
            "for a proxy audit (it will not qualify as physical R calibration)"
        )

    position = frame[["x", "y", "z"]].to_numpy(float)
    frame["distance_m"] = np.linalg.norm(position - pose, axis=1)
    frame["camera_depth_x_m"] = position[:, 0] - pose[:, 0]
    source_gap = frame.source_s.diff()
    jump = np.linalg.norm(np.diff(position, axis=0, prepend=np.nan), axis=1)
    boundary = (
        source_gap.isna()
        | source_gap.le(0.0)
        | source_gap.gt(config.track_gap_s)
        | pd.Series(jump, index=frame.index).gt(config.track_jump_m)
    )
    frame["track"] = boundary.cumsum().to_numpy(dtype=int)
    frame["trace"] = str(path)
    frame["session"] = path.stem
    frame["split"] = split
    frame["pose_source"] = pose_source
    frame["hit_plane_x"] = _hit_plane_for_path(path)
    frame = frame.reset_index(drop=True)
    metadata = {
        "path": str(path),
        "split": split,
        "camera_frames": int(len(frame)),
        "camera_tracks": int(frame.track.nunique()),
        "pose_source": pose_source,
        "logged_pose_complete_fraction": logged_fraction,
        "distance_min_m": float(frame.distance_m.min()) if len(frame) else math.nan,
        "distance_max_m": float(frame.distance_m.max()) if len(frame) else math.nan,
    }
    return frame, metadata


def _bounce_times(group: pd.DataFrame, config: AuditConfig) -> list[float]:
    ordered = group.sort_values("source_s").reset_index(drop=True)
    if len(ordered) < 3:
        return []
    t = ordered.source_s.to_numpy(float)
    z = ordered.z.to_numpy(float)
    x = ordered.x.to_numpy(float)
    y = ordered.y.to_numpy(float)
    result: list[float] = []
    for index in range(1, len(ordered) - 1):
        before = t[index] - t[index - 1]
        after = t[index + 1] - t[index]
        if not (0.005 <= before <= config.max_gap_s and 0.005 <= after <= config.max_gap_s):
            continue
        vz_before = (z[index] - z[index - 1]) / before
        vz_after = (z[index + 1] - z[index]) / after
        if (
            z[index] <= config.table_z + config.bounce_z_margin_m
            and -1.37 <= x[index] <= 0.10
            and abs(y[index]) <= 0.80
            and vz_before < -0.20
            and vz_after > 0.20
        ):
            result.append(float(t[index]))
    return result


def loo_polynomial_residuals(
    camera: pd.DataFrame,
    spec: DetrenderSpec,
    config: AuditConfig,
) -> pd.DataFrame:
    """Return locally de-trended high-frequency residual *proxies*.

    The target frame is excluded from the polynomial fit.  ``noise_amp`` is
    ``1 + sum(w**2)`` for the prediction weights, so ``residual/sqrt(noise_amp)``
    corrects the first-order variance inflation caused by noisy neighbours.
    It does not remove smooth-model bias, hence the mandatory second detrend.
    """

    rows: list[dict[str, object]] = []
    half = spec.half_window
    for (trace, track), original in camera.groupby(["trace", "track"], sort=False):
        group = original.sort_values("source_s").reset_index(drop=True)
        if len(group) < 2 * half + 1:
            continue
        bounce_times = _bounce_times(group, config)
        times = group.source_s.to_numpy(float)
        points = group[["x", "y", "z"]].to_numpy(float)
        for index in range(half, len(group) - half):
            selected = np.r_[np.arange(index - half, index), np.arange(index + 1, index + half + 1)]
            local_t = times[selected] - times[index]
            all_t = times[index - half : index + half + 1]
            if np.any(np.diff(all_t) <= 0.0) or float(np.max(np.diff(all_t))) > config.max_gap_s:
                continue
            if bounce_times and min(abs(times[index] - value) for value in bounce_times) <= config.bounce_guard_s:
                continue
            design = np.column_stack([local_t**power for power in range(spec.degree + 1)])
            if np.linalg.matrix_rank(design) != spec.degree + 1:
                continue
            weights = np.linalg.pinv(design)[0]
            prediction = weights @ points[selected]
            residual = points[index] - prediction
            noise_amp = 1.0 + float(weights @ weights)
            local_design = np.column_stack(
                [(all_t - times[index]) ** power for power in range(spec.degree + 1)]
            )
            local_coeff = np.linalg.lstsq(
                local_design, points[index - half : index + half + 1], rcond=None
            )[0]
            velocity = local_coeff[1]
            speed = float(np.linalg.norm(velocity))
            hit_plane = float(group.iloc[index].hit_plane_x)
            if (
                velocity[0] > -config.min_incoming_speed_mps
                or speed > config.max_speed_mps
                or points[index, 0] < hit_plane - config.hit_plane_margin_m
                or points[index, 2] <= config.table_z + 0.03
            ):
                continue
            row = group.iloc[index]
            rows.append(
                {
                    "trace": trace,
                    "session": str(row.session),
                    "split": str(row.split),
                    "track": int(track),
                    "seq": int(row.seq),
                    "source_s": float(row.source_s),
                    "distance_m": float(row.distance_m),
                    "camera_depth_x_m": float(row.camera_depth_x_m),
                    "pose_source": str(row.pose_source),
                    "detrender": spec.name,
                    "degree": spec.degree,
                    "half_window": spec.half_window,
                    "noise_amp": noise_amp,
                    "speed_mps": speed,
                    "residual_x": float(residual[0]),
                    "residual_y": float(residual[1]),
                    "residual_z": float(residual[2]),
                    "proxy_residual_x": float(residual[0] / math.sqrt(noise_amp)),
                    "proxy_residual_y": float(residual[1] / math.sqrt(noise_amp)),
                    "proxy_residual_z": float(residual[2] / math.sqrt(noise_amp)),
                }
            )
    return pd.DataFrame(rows)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        return math.nan
    order = np.argsort(values[valid])
    sorted_values = values[valid][order]
    sorted_weights = weights[valid][order]
    cutoff = 0.5 * float(sorted_weights.sum())
    index = int(np.searchsorted(np.cumsum(sorted_weights), cutoff, side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def pava_non_decreasing(values: Sequence[float], weights: Sequence[float]) -> np.ndarray:
    """Weighted pool-adjacent-violators algorithm."""

    values_array = np.asarray(values, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    if (
        values_array.ndim != 1
        or weights_array.shape != values_array.shape
        or not np.isfinite(values_array).all()
        or not np.isfinite(weights_array).all()
        or np.any(weights_array <= 0.0)
    ):
        raise ValueError("PAVA requires finite 1-D values and positive matching weights")
    blocks: list[list[float | int]] = []
    for index, (value, weight) in enumerate(zip(values_array, weights_array)):
        blocks.append([index, index, float(weight), float(value * weight)])
        while len(blocks) >= 2:
            previous = blocks[-2]
            current = blocks[-1]
            previous_mean = float(previous[3]) / float(previous[2])
            current_mean = float(current[3]) / float(current[2])
            if previous_mean <= current_mean:
                break
            blocks[-2:] = [[previous[0], current[1], float(previous[2]) + float(current[2]), float(previous[3]) + float(current[3])]]
    output = np.empty_like(values_array)
    for start, stop, weight, total in blocks:
        output[int(start) : int(stop) + 1] = float(total) / float(weight)
    return output


def _track_equal_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby(["session", "track"])["track"].transform("size").to_numpy(float)
    return 1.0 / np.maximum(counts, 1.0)


def _quantile_edges(distance: np.ndarray, bins: int) -> np.ndarray:
    edges = np.quantile(distance, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 4:
        raise ValueError("distance support has fewer than three non-degenerate bins")
    edges[0] -= 1.0e-9
    edges[-1] += 1.0e-9
    return edges


def fit_proxy_curves(
    train: pd.DataFrame,
    spec_name: str,
    config: AuditConfig,
    *,
    edges: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    selected = train[train.detrender.eq(spec_name)].copy()
    if len(selected) < config.min_train_rows:
        raise ValueError(f"{spec_name}: only {len(selected)} train proxy rows")
    if edges is None:
        edges = _quantile_edges(selected.distance_m.to_numpy(float), config.bins)
    selected["distance_bin"] = np.digitize(
        selected.distance_m.to_numpy(float), edges[1:-1], right=False
    )
    selected["sample_weight"] = _track_equal_weights(selected)
    rows: list[dict[str, float | int | str]] = []
    constants: dict[str, float] = {}
    all_weights = selected.sample_weight.to_numpy(float)
    for axis in AXES:
        absolute = np.abs(selected[f"proxy_residual_{axis}"].to_numpy(float))
        constants[axis] = max(weighted_median(absolute, all_weights) / GAUSSIAN_MEDIAN_ABS, 1.0e-5)
        raw_variance: list[float] = []
        bin_weights: list[float] = []
        bin_rows: list[tuple[int, pd.DataFrame]] = []
        for bin_index, group in selected.groupby("distance_bin", sort=True):
            if len(group) < config.min_rows_per_bin:
                continue
            weights = group.sample_weight.to_numpy(float)
            sigma = weighted_median(
                np.abs(group[f"proxy_residual_{axis}"].to_numpy(float)), weights
            ) / GAUSSIAN_MEDIAN_ABS
            raw_variance.append(max(float(sigma) ** 2, 1.0e-10))
            bin_weights.append(float(weights.sum()))
            bin_rows.append((int(bin_index), group))
        if len(bin_rows) < 3:
            raise ValueError(f"{spec_name}/{axis}: fewer than three populated distance bins")
        fitted_variance = pava_non_decreasing(raw_variance, bin_weights)
        for (bin_index, group), raw_var, fitted_var, weight in zip(
            bin_rows, raw_variance, fitted_variance, bin_weights
        ):
            rows.append(
                {
                    "detrender": spec_name,
                    "axis": axis,
                    "distance_bin": bin_index,
                    "distance_m": weighted_median(
                        group.distance_m.to_numpy(float), group.sample_weight.to_numpy(float)
                    ),
                    "distance_min_m": float(group.distance_m.min()),
                    "distance_max_m": float(group.distance_m.max()),
                    "rows": int(len(group)),
                    "tracks": int(group[["session", "track"]].drop_duplicates().shape[0]),
                    "effective_weight": weight,
                    "raw_sigma_m": math.sqrt(raw_var),
                    "fitted_sigma_m": math.sqrt(float(fitted_var)),
                    "fitted_variance_m2": float(fitted_var),
                }
            )
    return pd.DataFrame(rows), constants, edges


def interpolate_sigma(curves: pd.DataFrame, axis: str, distance: np.ndarray) -> np.ndarray:
    selected = curves[curves.axis.eq(axis)].sort_values("distance_m")
    if selected.empty:
        raise ValueError(f"no curve for axis {axis}")
    x = selected.distance_m.to_numpy(float)
    log_variance = np.log(selected.fitted_variance_m2.to_numpy(float))
    interpolated = np.interp(distance, x, log_variance, left=log_variance[0], right=log_variance[-1])
    return np.sqrt(np.exp(interpolated))


def evaluate_proxy_curves(
    residuals: pd.DataFrame,
    curves: pd.DataFrame,
    constants: dict[str, float],
    spec_name: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    selected = residuals[residuals.detrender.eq(spec_name)].copy()
    for split, split_frame in selected.groupby("split", sort=False):
        for axis in AXES:
            residual = split_frame[f"proxy_residual_{axis}"].to_numpy(float)
            distance = split_frame.distance_m.to_numpy(float)
            sigma_curve = interpolate_sigma(curves, axis, distance)
            sigma_constant = np.full_like(sigma_curve, constants[axis])
            # Clip only the quadratic term for an outlier-robust diagnostic;
            # raw residuals remain in residual_proxy.csv for full inspection.
            standard_curve = np.clip(residual / sigma_curve, -5.0, 5.0)
            standard_constant = np.clip(residual / sigma_constant, -5.0, 5.0)
            curve_nll = 0.5 * standard_curve**2 + np.log(sigma_curve)
            constant_nll = 0.5 * standard_constant**2 + np.log(sigma_constant)
            rows.append(
                {
                    "split": str(split),
                    "detrender": spec_name,
                    "axis": axis,
                    "rows": int(len(split_frame)),
                    "sessions": int(split_frame.session.nunique()),
                    "tracks": int(split_frame[["session", "track"]].drop_duplicates().shape[0]),
                    "constant_sigma_m": constants[axis],
                    "curve_sigma_near_m": float(interpolate_sigma(curves, axis, np.array([np.quantile(distance, 0.2)]))[0]),
                    "curve_sigma_far_m": float(interpolate_sigma(curves, axis, np.array([np.quantile(distance, 0.8)]))[0]),
                    "curve_to_constant_delta_nll": float(np.mean(curve_nll - constant_nll)),
                    "constant_coverage_1sigma": float(np.mean(np.abs(residual) <= sigma_constant)),
                    "curve_coverage_1sigma": float(np.mean(np.abs(residual) <= sigma_curve)),
                    "signed_median_m": float(np.median(residual)),
                    "absolute_median_m": float(np.median(np.abs(residual))),
                }
            )
    return pd.DataFrame(rows)


def profile_log_rmse(reference: pd.DataFrame, sensitivity: pd.DataFrame) -> dict[str, float]:
    lower = max(float(reference.distance_m.min()), float(sensitivity.distance_m.min()))
    upper = min(float(reference.distance_m.max()), float(sensitivity.distance_m.max()))
    grid = np.linspace(lower, upper, 41)
    result: dict[str, float] = {}
    for axis in AXES:
        first = interpolate_sigma(reference, axis, grid)
        second = interpolate_sigma(sensitivity, axis, grid)
        result[axis] = float(np.sqrt(np.mean(np.log(first / second) ** 2)))
    return result


def _session_far_near_ratios(residuals: pd.DataFrame, spec_name: str) -> pd.DataFrame:
    selected = residuals[residuals.detrender.eq(spec_name)].copy()
    rows: list[dict[str, object]] = []
    for (split, session), group in selected.groupby(["split", "session"], sort=False):
        low, high = np.quantile(group.distance_m, [0.33, 0.67])
        near = group[group.distance_m <= low]
        far = group[group.distance_m >= high]
        for axis in AXES:
            near_sigma = float(np.median(np.abs(near[f"proxy_residual_{axis}"])) / GAUSSIAN_MEDIAN_ABS)
            far_sigma = float(np.median(np.abs(far[f"proxy_residual_{axis}"])) / GAUSSIAN_MEDIAN_ABS)
            rows.append(
                {
                    "split": str(split),
                    "session": str(session),
                    "axis": axis,
                    "rows": int(len(group)),
                    "near_rows": int(len(near)),
                    "far_rows": int(len(far)),
                    "near_distance_max_m": float(low),
                    "far_distance_min_m": float(high),
                    "near_sigma_m": near_sigma,
                    "far_sigma_m": far_sigma,
                    "far_to_near_sigma_ratio": far_sigma / max(near_sigma, 1.0e-9),
                }
            )
    return pd.DataFrame(rows)


def assess_identifiability(
    residuals: pd.DataFrame,
    curves_by_spec: dict[str, pd.DataFrame],
    evaluation: pd.DataFrame,
    metadata: list[dict[str, object]],
    config: AuditConfig,
) -> dict[str, object]:
    reference_name = DEFAULT_DETRENDERS[0].name
    sensitivity_name = DEFAULT_DETRENDERS[1].name
    reference_rows = residuals[residuals.detrender.eq(reference_name)]
    train_rows = reference_rows[reference_rows.split.eq("train")]
    validation_rows = reference_rows[reference_rows.split.eq("validation")]
    profile_rmse = profile_log_rmse(
        curves_by_spec[reference_name], curves_by_spec[sensitivity_name]
    )
    validation_eval = evaluation[
        evaluation.split.eq("validation") & evaluation.detrender.eq(reference_name)
    ]
    validation_axis_delta = {
        str(row.axis): float(row.curve_to_constant_delta_nll)
        for row in validation_eval.itertuples(index=False)
    }
    validation_aggregate_delta = (
        float(validation_eval.curve_to_constant_delta_nll.mean())
        if len(validation_eval)
        else math.nan
    )
    gates = {
        "independent_position_reference_present": False,
        "all_train_camera_poses_logged": all(
            item["pose_source"] == "logged_camera_pose_world"
            for item in metadata
            if item["split"] == "train"
        ),
        "enough_train_sessions": train_rows.session.nunique() >= config.min_train_sessions,
        "enough_validation_sessions": validation_rows.session.nunique() >= config.min_validation_sessions,
        "enough_train_proxy_rows": len(train_rows) >= config.min_train_rows,
        "enough_validation_proxy_rows": len(validation_rows) >= config.min_validation_rows,
        "detrender_profile_stable": all(
            value <= config.max_profile_log_rmse for value in profile_rmse.values()
        ),
        "validation_curve_improves_aggregate": math.isfinite(validation_aggregate_delta)
        and validation_aggregate_delta <= -config.min_validation_aggregate_nll_gain,
        "validation_no_axis_regresses": bool(validation_axis_delta)
        and all(
            value <= config.max_validation_axis_nll_regression
            for value in validation_axis_delta.values()
        ),
    }
    proxy_keys = [
        "enough_train_sessions",
        "enough_validation_sessions",
        "enough_train_proxy_rows",
        "enough_validation_proxy_rows",
        "detrender_profile_stable",
        "validation_curve_improves_aggregate",
        "validation_no_axis_regresses",
    ]
    proxy_candidate = all(bool(gates[key]) for key in proxy_keys)
    deployment_go = bool(gates["independent_position_reference_present"]) and proxy_candidate
    reasons = []
    if not gates["independent_position_reference_present"]:
        reasons.append(
            "single dynamic stereo stream has no independent per-frame truth; local residual still mixes camera noise with trajectory/model error"
        )
    if not gates["all_train_camera_poses_logged"]:
        reasons.append(
            "at least one train session uses an explicit fallback camera pose rather than a logged pose"
        )
    for key in proxy_keys:
        if not gates[key]:
            reasons.append(f"proxy gate failed: {key}")
    return {
        "measurement_r_deployment_go": deployment_go,
        "proxy_candidate_for_offline_ab": proxy_candidate,
        "formal_decision": "GO" if deployment_go else "NO-GO",
        "gates": gates,
        "reasons": reasons,
        "profile_log_rmse": profile_rmse,
        "validation_axis_delta_nll": validation_axis_delta,
        "validation_aggregate_delta_nll": validation_aggregate_delta,
        "train_sessions": int(train_rows.session.nunique()),
        "validation_sessions": int(validation_rows.session.nunique()),
        "train_proxy_rows": int(len(train_rows)),
        "validation_proxy_rows": int(len(validation_rows)),
        "interpretation": (
            "candidate curves estimate high-frequency repeatability only; they are not physical camera R and must not be copied into C++/online configuration"
        ),
    }


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_report(
    path: Path,
    admission: dict[str, object],
    curves: pd.DataFrame,
    evaluation: pd.DataFrame,
    session_ratios: pd.DataFrame,
) -> None:
    lines = [
        "# 距离相关相机观测协方差可识别性审计",
        "",
        f"正式结论：**{admission['formal_decision']}**。",
        "",
        "现有 CSV 是单路动态双目位置序列，没有同一时刻的独立高精度球位姿真值。"
        "局部留一多项式只能估计高频可重复性残差，不能把相机测量噪声与真实曲率、旋转、"
        "反弹和去趋势误差唯一分离。因此候选曲线不能解释为真实 R，也不能直接接入在线 C++。",
        "",
        f"离线代理候选：`{admission['proxy_candidate_for_offline_ab']}`；"
        f"train/validation session=`{admission['train_sessions']}/{admission['validation_sessions']}`，"
        f"proxy rows=`{admission['train_proxy_rows']}/{admission['validation_proxy_rows']}`。",
        "",
        "## 未通过原因",
        "",
    ]
    lines.extend(f"- {reason}" for reason in admission["reasons"])
    lines.extend(
        [
            "",
            "## 单调各向异性代理曲线",
            "",
            "下表的 sigma 是局部留一高频残差代理；R 候选为 `diag(sigma_x^2,sigma_y^2,sigma_z^2)`。",
            "",
            "| detrend | axis | distance m | raw sigma mm | monotone sigma mm | rows | tracks |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in curves.sort_values(["detrender", "axis", "distance_m"]).itertuples(index=False):
        lines.append(
            f"| {row.detrender} | {row.axis} | {row.distance_m:.3f} | "
            f"{1000.0 * row.raw_sigma_m:.2f} | {1000.0 * row.fitted_sigma_m:.2f} | "
            f"{row.rows} | {row.tracks} |"
        )
    lines.extend(
        [
            "",
            "## 留出集相对常数代理",
            "",
            "`delta NLL < 0` 表示距离曲线优于仅用 train 拟合的常数；二次项在 5 sigma 截断，"
            "原始残差完整保留在 CSV。",
            "",
            "| split | detrend | axis | rows | delta NLL | constant/curve 1sigma coverage |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in evaluation.sort_values(["split", "detrender", "axis"]).itertuples(index=False):
        lines.append(
            f"| {row.split} | {row.detrender} | {row.axis} | {row.rows} | "
            f"{row.curve_to_constant_delta_nll:.4f} | "
            f"{row.constant_coverage_1sigma:.3f}/{row.curve_coverage_1sigma:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 正确的下一步数据",
            "",
            "- 若只想先做离线 predictor A/B：可以把代理曲线作为弱候选，但必须保留固定 R 基线，"
            "并由完整因果 hit-plane/门控指标决定是否继续。",
            "- 若要辨识真正 `R(distance)`：需同步独立参考，例如固定相机拍静止标定球的多距离长序列，"
            "或外部高帧率/高精度系统给出同时间戳 3-D 真值；至少 3 个采集 session、2 个独立验证 session。",
            "- 动态球参考必须比待标定相机明显更准，并校准时间、外参；否则参考误差仍会被写进 R。",
            "",
            "`session_far_near_ratios.csv` 仅用于检查趋势是否跨 session 一致，不参与 curve fit。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--validation", type=Path, action="append", required=True)
    parser.add_argument("--test", type=Path, action="append", default=[])
    parser.add_argument("--posthoc", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--fallback-camera-world",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="explicit diagnostic-only camera world position for logs without camera_pose_world",
    )
    parser.add_argument("--bins", type=int, default=6)
    args = parser.parse_args()

    split_paths = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
        "posthoc": args.posthoc,
    }
    _validate_split_paths(split_paths)
    config = AuditConfig(bins=args.bins)
    fallback = tuple(args.fallback_camera_world) if args.fallback_camera_world else None
    output = args.output_dir.expanduser().resolve()
    _prepare_output_dir(output)

    camera_frames = []
    metadata = []
    for split, paths in split_paths.items():
        for path in paths:
            print(f"[load] {split}: {path}", flush=True)
            camera, trace_metadata = load_camera_track(path, split, fallback, config)
            camera_frames.append(camera)
            metadata.append(trace_metadata)
    all_camera = pd.concat(camera_frames, ignore_index=True)

    residual_parts = []
    for spec in DEFAULT_DETRENDERS:
        print(f"[detrend] {spec.name}", flush=True)
        residual_parts.append(loo_polynomial_residuals(all_camera, spec, config))
    residuals = pd.concat(residual_parts, ignore_index=True)
    if residuals.empty:
        raise ValueError("no eligible local residual proxies")

    train = residuals[residuals.split.eq("train")]
    reference_curve, reference_constants, edges = fit_proxy_curves(
        train, DEFAULT_DETRENDERS[0].name, config
    )
    sensitivity_curve, sensitivity_constants, _ = fit_proxy_curves(
        train, DEFAULT_DETRENDERS[1].name, config, edges=edges
    )
    curves_by_spec = {
        DEFAULT_DETRENDERS[0].name: reference_curve,
        DEFAULT_DETRENDERS[1].name: sensitivity_curve,
    }
    curves = pd.concat([reference_curve, sensitivity_curve], ignore_index=True)
    evaluations = []
    for spec, constants in (
        (DEFAULT_DETRENDERS[0], reference_constants),
        (DEFAULT_DETRENDERS[1], sensitivity_constants),
    ):
        evaluations.append(
            evaluate_proxy_curves(residuals, curves_by_spec[spec.name], constants, spec.name)
        )
    evaluation = pd.concat(evaluations, ignore_index=True)
    session_ratios = _session_far_near_ratios(residuals, DEFAULT_DETRENDERS[0].name)
    admission = assess_identifiability(
        residuals, curves_by_spec, evaluation, metadata, config
    )

    residuals.to_csv(output / "residual_proxy.csv", index=False)
    curves.to_csv(output / "distance_r_proxy_curves.csv", index=False)
    evaluation.to_csv(output / "proxy_evaluation.csv", index=False)
    session_ratios.to_csv(output / "session_far_near_ratios.csv", index=False)
    sources = [
        {
            "split": split,
            **_dataset_identity(path),
        }
        for split, paths in split_paths.items()
        for path in paths
    ]
    tool_sources = [
        {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256_file(Path(__file__).resolve()),
        }
    ]
    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "config": asdict(config),
        "detrenders": [asdict(item) for item in DEFAULT_DETRENDERS],
        "fallback_camera_world": fallback,
        "distance_definition": "Euclidean distance between table-world ball position and camera world position",
        "measurement_residual_contract": (
            "leave-one-out local polynomial high-frequency repeatability proxy; not independent truth"
        ),
        "split_contract": {
            "train": "fit quantile knots, constant baseline, and monotone curves",
            "validation": "development admission only",
            "test": "report only",
            "posthoc": "report only; never model selection",
        },
        "datasets": sources,
        "trace_metadata": metadata,
        "tool_sources": tool_sources,
        "admission": _json_safe(admission),
    }
    (output / "manifest.json").write_text(
        json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(output / "report.md", admission, curves, evaluation, session_ratios)
    print(
        f"[result] {admission['formal_decision']} deployment; "
        f"proxy_candidate={admission['proxy_candidate_for_offline_ab']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
