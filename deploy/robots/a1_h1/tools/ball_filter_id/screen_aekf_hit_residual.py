#!/usr/bin/env python3
"""Screen a bounded causal hit-plane residual on frozen AEKF ledgers.

This is deliberately an offline development tool.  It does not import ROS,
publish a ball state, alter the camera service, control the robot, or mutate a
training run.  Strict future crossings are labels only; model inputs are values
already available at the recorded actor decision tick.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from aekf_hit_residual import (
    ResidualBounds,
    TinyMLPResidual,
    WeightedRidgeResidual,
    WeightedStandardizer,
    apply_bounded_residual,
    assert_causal_feature_contract,
    ball_equal_sample_weights,
)


METHOD = "aekf_cont_delay0ms"
FEATURE_COLUMNS = (
    "tick_state_x",
    "tick_state_y",
    "tick_state_z",
    "tick_state_vx",
    "tick_state_vy",
    "tick_state_vz",
    "base_pred_y",
    "base_pred_z",
    "base_horizon_s",
    "base_pred_vx",
    "base_pred_vy",
    "base_pred_vz",
    "camera_depth_m",
    "state_source_age_s",
    "state_recv_age_s",
    "source_age_s",
    "recv_age_s",
    "last_innovation_m",
    "last_mahalanobis",
    "last_measurement_accepted",
    "consecutive_rejections",
    "candidate_count",
    "post_event_q_vel_scale_active",
    "measurement_sigma_x",
    "measurement_sigma_y",
    "measurement_sigma_z",
    "last_reacquired",
    "time_since_reacquire_s",
)
TARGET_COLUMNS = ("target_delta_y", "target_delta_z", "target_delta_t")
BUCKETS = {
    "050_100ms_stability": (0.05, 0.10),
    "100_200ms_primary": (0.10, 0.20),
    "200_300ms_support": (0.20, 0.30),
    "300_400ms_far": (0.30, 0.40 + 1.0e-12),
    "100_300ms_combined": (0.10, 0.30),
    "050_400ms_all": (0.05, 0.40 + 1.0e-12),
}
CAMERA_WORLD_X = -1.8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": _sha256(path),
    }


def _actor_ranges(manifest_path: Path) -> dict[str, tuple[float, float, float, float]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    output: dict[str, tuple[float, float, float, float]] = {}
    for item in payload.get("datasets", []):
        y_range = item.get("actor_y_range")
        z_range = item.get("actor_z_range")
        if not y_range or not z_range:
            raise ValueError(f"manifest dataset lacks actor ranges: {item}")
        output[Path(item["path"]).name] = (
            float(y_range[0]),
            float(y_range[1]),
            float(z_range[0]),
            float(z_range[1]),
        )
    return output


def _require_columns(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{source} missing required columns: {missing}")


def load_ledger(ledger_path: Path, role: str) -> pd.DataFrame:
    manifest_path = ledger_path.parent / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing sibling manifest: {manifest_path}")
    ranges = _actor_ranges(manifest_path)
    frame = pd.read_csv(ledger_path, low_memory=False)
    required = {
        "trace",
        "split",
        "track",
        "gate_seq",
        "decision_t",
        "truth_t",
        "truth_y",
        "truth_z",
        "true_horizon_s",
        "method",
        "current_ball_posterior",
        "state_available",
        "raw_filter_projection_available",
        "raw_filter_pred_y",
        "raw_filter_pred_z",
        "raw_filter_pred_t",
        "raw_filter_pred_vx",
        "raw_filter_pred_vy",
        "raw_filter_pred_vz",
        *FEATURE_COLUMNS,
    }
    # Derived causal names in FEATURE_COLUMNS are filled below.
    required.difference_update(
        {"base_pred_y", "base_pred_z", "base_horizon_s", "base_pred_vx",
         "base_pred_vy", "base_pred_vz", "camera_depth_m"}
    )
    _require_columns(frame, required, ledger_path)
    frame = frame.loc[frame.method.eq(METHOD)].copy()
    if frame.empty:
        raise ValueError(f"{ledger_path} contains no {METHOD!r} rows")
    frame["base_pred_y"] = pd.to_numeric(frame.raw_filter_pred_y, errors="coerce")
    frame["base_pred_z"] = pd.to_numeric(frame.raw_filter_pred_z, errors="coerce")
    frame["base_horizon_s"] = (
        pd.to_numeric(frame.raw_filter_pred_t, errors="coerce")
        - pd.to_numeric(frame.decision_t, errors="coerce")
    )
    for axis in ("vx", "vy", "vz"):
        frame[f"base_pred_{axis}"] = pd.to_numeric(
            frame[f"raw_filter_pred_{axis}"], errors="coerce"
        )
    frame["camera_depth_m"] = pd.to_numeric(
        frame.tick_state_x, errors="coerce"
    ) - CAMERA_WORLD_X
    truth_ns = np.rint(pd.to_numeric(frame.truth_t, errors="coerce") * 1.0e9)
    frame["ball_id"] = (
        frame.trace.astype(str)
        + "|"
        + frame.track.astype("Int64").astype(str)
        + "|"
        + pd.Series(truth_ns, index=frame.index).astype("Int64").astype(str)
    )
    frame["session"] = frame.trace.astype(str)
    frame["dataset_role"] = role
    frame["target_delta_y"] = pd.to_numeric(frame.truth_y, errors="coerce") - frame.base_pred_y
    frame["target_delta_z"] = pd.to_numeric(frame.truth_z, errors="coerce") - frame.base_pred_z
    frame["target_delta_t"] = pd.to_numeric(frame.truth_t, errors="coerce") - pd.to_numeric(
        frame.raw_filter_pred_t, errors="coerce"
    )
    bounds = frame.trace.map(ranges)
    if bounds.isna().any():
        missing = sorted(frame.loc[bounds.isna(), "trace"].unique().tolist())
        raise ValueError(f"actor ranges absent for traces: {missing}")
    frame[["actor_y_min", "actor_y_max", "actor_z_min", "actor_z_max"]] = pd.DataFrame(
        bounds.tolist(), index=frame.index
    )
    numeric = set(FEATURE_COLUMNS) | set(TARGET_COLUMNS) | {
        "true_horizon_s", "decision_t", "truth_t", "truth_y", "truth_z",
        "current_ball_posterior", "state_available", "raw_filter_projection_available",
    }
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    finite_target = np.isfinite(frame[list(TARGET_COLUMNS)].to_numpy(float)).all(axis=1)
    frame["base_available"] = (
        frame.current_ball_posterior.gt(0.5)
        & frame.state_available.gt(0.5)
        & frame.raw_filter_projection_available.gt(0.5)
        & finite_target
        & np.isfinite(frame.base_horizon_s)
    )
    return frame.reset_index(drop=True)


def fitting_rows(frame: pd.DataFrame) -> pd.DataFrame:
    horizon = frame.true_horizon_s
    # 50--100 ms is intentionally excluded from the fit.  It is kept as an
    # admission window to reveal late correction chatter.
    selected = frame.base_available & horizon.ge(0.10) & horizon.le(0.40)
    output = frame.loc[selected].copy()
    if output.empty:
        raise ValueError("no eligible 100--400 ms fitting rows")
    return output


def _weighted_loss(frame: pd.DataFrame, prediction: np.ndarray, bounds: ResidualBounds) -> float:
    weight = ball_equal_sample_weights(frame)
    keep = weight > 0.0
    if not keep.any():
        return math.inf
    target = frame.loc[:, TARGET_COLUMNS].to_numpy(float)
    normalized = np.abs((target - prediction) / bounds.array())
    return float(np.sum(weight[keep, None] * normalized[keep]) / (3.0 * weight[keep].sum()))


def _fit_ridge(
    train: pd.DataFrame, alpha: float, bounds: ResidualBounds
) -> tuple[WeightedStandardizer, WeightedRidgeResidual]:
    weight = ball_equal_sample_weights(train)
    scaler = WeightedStandardizer.fit(train.loc[:, FEATURE_COLUMNS].to_numpy(float), weight)
    x = scaler.transform(train.loc[:, FEATURE_COLUMNS].to_numpy(float))
    model = WeightedRidgeResidual.fit(
        x, train.loc[:, TARGET_COLUMNS].to_numpy(float), weight, bounds=bounds, alpha=alpha
    )
    return scaler, model


def _fit_mlp(
    train: pd.DataFrame, bounds: ResidualBounds, seed: int
) -> tuple[WeightedStandardizer, TinyMLPResidual]:
    weight = ball_equal_sample_weights(train)
    scaler = WeightedStandardizer.fit(train.loc[:, FEATURE_COLUMNS].to_numpy(float), weight)
    x = scaler.transform(train.loc[:, FEATURE_COLUMNS].to_numpy(float))
    model = TinyMLPResidual.fit(
        x,
        train.loc[:, TARGET_COLUMNS].to_numpy(float),
        weight,
        bounds=bounds,
        seed=seed,
        hidden=16,
        epochs=500,
        learning_rate=2.0e-3,
        l2=2.0e-3,
        huber_delta=0.20,
    )
    return scaler, model


def train_session_loso(
    train: pd.DataFrame, bounds: ResidualBounds
) -> tuple[float, dict[str, float]]:
    sessions = sorted(train.session.unique().tolist())
    if len(sessions) < 2:
        raise ValueError("train-session LOSO requires at least two sessions")
    scores: dict[str, float] = {}
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        fold_scores = []
        for held_out in sessions:
            fit = train.loc[train.session.ne(held_out)]
            evaluate = train.loc[train.session.eq(held_out)]
            scaler, model = _fit_ridge(fit, alpha, bounds)
            prediction = model.predict(
                scaler.transform(evaluate.loc[:, FEATURE_COLUMNS].to_numpy(float))
            )
            fold_scores.append(_weighted_loss(evaluate, prediction, bounds))
        scores[f"ridge_alpha_{alpha:g}"] = float(np.mean(fold_scores))
    mlp_scores = []
    for held_out in sessions:
        fit = train.loc[train.session.ne(held_out)]
        evaluate = train.loc[train.session.eq(held_out)]
        scaler, model = _fit_mlp(fit, bounds, seed=20260811)
        prediction = model.predict(
            scaler.transform(evaluate.loc[:, FEATURE_COLUMNS].to_numpy(float))
        )
        mlp_scores.append(_weighted_loss(evaluate, prediction, bounds))
    scores["tiny_mlp_fixed"] = float(np.mean(mlp_scores))
    best_alpha_name = min(
        (name for name in scores if name.startswith("ridge_alpha_")), key=scores.get
    )
    return float(best_alpha_name.rsplit("_", 1)[1]), scores


def _corrected(
    frame: pd.DataFrame,
    scaler: WeightedStandardizer | None,
    predictor: Callable[[np.ndarray], np.ndarray] | None,
    bounds: ResidualBounds,
) -> pd.DataFrame:
    if scaler is None or predictor is None:
        delta = np.zeros((len(frame), 3), dtype=np.float64)
    else:
        features = scaler.transform(frame.loc[:, FEATURE_COLUMNS].to_numpy(float))
        delta = predictor(features)
    output = apply_bounded_residual(frame, delta, bounds)
    output["available"] = (
        frame.current_ball_posterior.gt(0.5)
        & frame.state_available.gt(0.5)
        & frame.raw_filter_projection_available.gt(0.5)
        & np.isfinite(output[["pred_y", "pred_z", "pred_t"]].to_numpy(float)).all(axis=1)
    )
    output["error_y"] = output.pred_y - output.truth_y
    output["error_z"] = output.pred_z - output.truth_z
    output["error_t"] = output.pred_t - output.truth_t
    return output


def _metric_rows(frame: pd.DataFrame, model_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in sorted(frame.dataset_role.unique().tolist()):
        split_frame = frame.loc[frame.dataset_role.eq(split)]
        for bucket_name, (lower, upper) in BUCKETS.items():
            bucket = split_frame.loc[
                split_frame.true_horizon_s.ge(lower) & split_frame.true_horizon_s.lt(upper)
            ].copy()
            if bucket.empty:
                continue
            valid = bucket.loc[bucket.available].copy()
            row: dict[str, object] = {
                "model": model_name,
                "split": split,
                "bucket": bucket_name,
                "rows": int(len(bucket)),
                "balls": int(bucket.ball_id.nunique()),
                "available_rows": int(len(valid)),
                "available_balls": int(valid.ball_id.nunique()),
                "coverage_pct": 100.0 * float(bucket.available.mean()),
            }
            if valid.empty:
                for name in (
                    "y_mae_m", "y_p95_m", "z_mae_m", "z_p95_m", "t_mae_s", "t_p95_s",
                    "yz_mae_m", "yz_p95_m", "false_yz_pct", "jump_yz_p95_m", "jump_t_p95_s",
                ):
                    row[name] = math.nan
                rows.append(row)
                continue
            per_ball = valid.groupby("ball_id", sort=False).agg(
                y_abs=("error_y", lambda x: float(np.mean(np.abs(x)))),
                z_abs=("error_z", lambda x: float(np.mean(np.abs(x)))),
                t_abs=("error_t", lambda x: float(np.mean(np.abs(x)))),
            )
            yz = np.hypot(valid.error_y.to_numpy(float), valid.error_z.to_numpy(float))
            per_ball_yz = pd.Series(yz, index=valid.index).groupby(valid.ball_id).mean()
            per_ball_false = pd.Series(yz > 0.15, index=valid.index).groupby(valid.ball_id).mean()
            row.update(
                y_mae_m=float(per_ball.y_abs.mean()),
                y_p95_m=float(per_ball.y_abs.quantile(0.95)),
                z_mae_m=float(per_ball.z_abs.mean()),
                z_p95_m=float(per_ball.z_abs.quantile(0.95)),
                t_mae_s=float(per_ball.t_abs.mean()),
                t_p95_s=float(per_ball.t_abs.quantile(0.95)),
                yz_mae_m=float(per_ball_yz.mean()),
                yz_p95_m=float(per_ball_yz.quantile(0.95)),
                false_yz_pct=100.0 * float(per_ball_false.mean()),
            )
            jumps_yz: list[float] = []
            jumps_t: list[float] = []
            for _, ball in valid.sort_values(["ball_id", "decision_t"]).groupby("ball_id"):
                if len(ball) < 2:
                    continue
                jumps_yz.extend(
                    np.hypot(ball.pred_y.diff().iloc[1:], ball.pred_z.diff().iloc[1:]).tolist()
                )
                jumps_t.extend(np.abs(ball.pred_t.diff().iloc[1:]).tolist())
            row["jump_yz_p95_m"] = float(np.quantile(jumps_yz, 0.95)) if jumps_yz else math.nan
            row["jump_t_p95_s"] = float(np.quantile(jumps_t, 0.95)) if jumps_t else math.nan
            rows.append(row)
    return rows


def _serialize_model(
    scaler: WeightedStandardizer,
    ridge: WeightedRidgeResidual,
    mlp: TinyMLPResidual,
) -> dict[str, object]:
    return {
        "feature_columns": list(FEATURE_COLUMNS),
        "standardizer": {"mean": scaler.mean.tolist(), "scale": scaler.scale.tolist()},
        "ridge": {
            "alpha": ridge.alpha,
            "coefficient": ridge.coefficient.tolist(),
            "intercept": ridge.intercept.tolist(),
            "bounds": asdict(ridge.bounds),
        },
        "tiny_mlp": {
            "w1": mlp.w1.tolist(), "b1": mlp.b1.tolist(),
            "w2": mlp.w2.tolist(), "b2": mlp.b2.tolist(),
            "bounds": asdict(mlp.bounds),
            "training_loss_first": mlp.training_loss[0],
            "training_loss_last": mlp.training_loss[-1],
        },
    }


def _row(metrics: pd.DataFrame, model: str, split: str, bucket: str) -> pd.Series | None:
    match = metrics[
        metrics.model.eq(model) & metrics.split.eq(split) & metrics.bucket.eq(bucket)
    ]
    return None if match.empty else match.iloc[0]


def admission(metrics: pd.DataFrame, candidate: str) -> tuple[str, list[str]]:
    reasons: list[str] = []
    for split in ("validation", "test", "stress"):
        base = _row(metrics, "zero_residual", split, "100_200ms_primary")
        trial = _row(metrics, candidate, split, "100_200ms_primary")
        if base is None or trial is None:
            reasons.append(f"{split}: missing primary-window metrics")
            continue
        if float(base.coverage_pct) - float(trial.coverage_pct) > 2.0:
            reasons.append(f"{split}: coverage regressed by >2 pp")
        if float(trial.false_yz_pct) > float(base.false_yz_pct) + 1.0e-9:
            reasons.append(f"{split}: false-yz regressed")
        if float(trial.t_p95_s) > 0.040:
            reasons.append(f"{split}: t P95 exceeds 40 ms")
        for column, tolerance in (("y_mae_m", 0.002), ("z_mae_m", 0.002), ("t_mae_s", 0.002)):
            if float(trial[column]) > float(base[column]) + tolerance:
                reasons.append(f"{split}: {column} regressed beyond tolerance")
    for split in ("validation", "test", "stress"):
        base = _row(metrics, "zero_residual", split, "050_100ms_stability")
        trial = _row(metrics, candidate, split, "050_100ms_stability")
        if base is None or trial is None or not np.isfinite(float(base.jump_yz_p95_m)):
            continue
        if float(trial.jump_yz_p95_m) > 0.70 * float(base.jump_yz_p95_m):
            reasons.append(f"{split}: 50-100 ms yz jump P95 did not fall by 30%")
    return ("GO" if not reasons else "NO-GO"), reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-ledger", type=Path, required=True)
    parser.add_argument("--v7-posthoc-ledger", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {args.output_dir}")
    assert_causal_feature_contract(FEATURE_COLUMNS)
    v6 = load_ledger(args.v6_ledger.resolve(), "v6_" + "development")
    # Preserve the frozen split names from the v6 ledger.
    v6["dataset_role"] = v6.split.astype(str)
    frames = [v6]
    if args.v7_posthoc_ledger:
        v7 = load_ledger(args.v7_posthoc_ledger.resolve(), "v7_posthoc")
        if set(v7.split.unique()) != {"posthoc"}:
            raise ValueError("v7 ledger must be posthoc-only; it cannot enter selection")
        v7["dataset_role"] = "v7_posthoc"
        frames.append(v7)
    all_rows = pd.concat(frames, ignore_index=True)
    train = fitting_rows(v6.loc[v6.split.eq("train")])
    if train.ball_id.nunique() < 150:
        raise ValueError("too few independent train balls for the declared v0 screen")
    bounds = ResidualBounds()
    best_alpha, loso_scores = train_session_loso(train, bounds)
    scaler, ridge = _fit_ridge(train, best_alpha, bounds)
    _, mlp = _fit_mlp(train, bounds, seed=20260811)
    # Both learners intentionally share the identical all-train scaler.
    models: dict[str, tuple[WeightedStandardizer | None, Callable[[np.ndarray], np.ndarray] | None]] = {
        "zero_residual": (None, None),
        "ridge_residual": (scaler, ridge.predict),
        "tiny_mlp_residual": (scaler, mlp.predict),
    }
    metric_rows: list[dict[str, object]] = []
    corrected_ledgers: list[pd.DataFrame] = []
    for name, (model_scaler, predictor) in models.items():
        corrected = _corrected(all_rows, model_scaler, predictor, bounds)
        corrected["model"] = name
        metric_rows.extend(_metric_rows(corrected, name))
        corrected_ledgers.append(
            corrected.loc[:, [
                "trace", "dataset_role", "track", "gate_seq", "decision_t", "truth_t",
                "true_horizon_s", "ball_id", "model", "available", "pred_y", "pred_z", "pred_t",
                "error_y", "error_z", "error_t", "delta_y", "delta_z", "delta_t",
            ]]
        )
    metrics = pd.DataFrame(metric_rows)
    chosen = "ridge_residual" if loso_scores[f"ridge_alpha_{best_alpha:g}"] <= loso_scores["tiny_mlp_fixed"] else "tiny_mlp_residual"
    result, reasons = admission(metrics, chosen)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    pd.concat(corrected_ledgers, ignore_index=True).to_csv(
        args.output_dir / "corrected_decision_ledger.csv", index=False
    )
    (args.output_dir / "model_parameters.json").write_text(
        json.dumps(_serialize_model(scaler, ridge, mlp), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    input_paths = [args.v6_ledger.resolve()]
    if args.v7_posthoc_ledger:
        input_paths.append(args.v7_posthoc_ledger.resolve())
    source_paths = [Path(__file__).resolve(), Path(__file__).with_name("aekf_hit_residual.py")]
    manifest = {
        "schema": "a1_aekf_hit_residual_screen_v1",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "purpose": "offline causal feasibility screen only; no online, ROS, robot, camera, cloud, or training mutation",
        "base_method": METHOD,
        "feature_columns": list(FEATURE_COLUMNS),
        "forbidden_feature_contract": "truth/target/label/future/error fields are labels or evaluation only",
        "label_contract": "strict future hit-plane crossing; dy,dz,dt relative to unclamped fixed-AEKF raw projection",
        "split_contract": "whole recorded sessions; v7 is posthoc only",
        "weight_contract": "each ball total weight one; 100-200=1, 200-300=0.6, 300-400=0.25; 50-100 admission only",
        "selection_contract": "ridge alpha and ridge-vs-MLP choice use train-session LOSO only",
        "known_limitation": "post-projection ledger screen; it preserves existing AEKF availability and actor clamps but is not an online C++ shadow or a new final holdout",
        "bounds": asdict(bounds),
        "train_rows": int(len(train)),
        "train_balls": int(train.ball_id.nunique()),
        "train_sessions": sorted(train.session.unique().tolist()),
        "best_ridge_alpha": best_alpha,
        "loso_scores": loso_scores,
        "chosen_by_train_loso": chosen,
        "admission": result,
        "admission_reasons": reasons,
        "inputs": [_identity(path) for path in input_paths],
        "input_manifests": [_identity(path.parent / "dataset_manifest.json") for path in input_paths],
        "sources": [_identity(path) for path in source_paths],
    }
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    primary = metrics.loc[
        metrics.bucket.eq("100_200ms_primary")
        & metrics.model.isin(["zero_residual", chosen])
    ].copy()
    lines = [
        "# AEKF 击球面小残差模型离线筛选", "",
        f"结论：**{result}**（选型 `{chosen}`，仅由两个 train session 的 LOSO 决定）。", "",
        f"现有训练数据：{train.ball_id.nunique()} 个独立球、{len(train)} 个 100--400 ms 因果 tick；足够做 v0 可行性筛选，但不是最终上线数据。", "",
        "## 100--200 ms 主窗口", "",
        "| split | model | y MAE cm | z MAE cm | t MAE ms | t P95 ms | coverage % | false-yz % |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.split} | {row.model} | {100*row.y_mae_m:.2f} | {100*row.z_mae_m:.2f} | {1000*row.t_mae_s:.1f} | {1000*row.t_p95_s:.1f} | {row.coverage_pct:.1f} | {row.false_yz_pct:.1f} |"
        )
    lines += ["", "## 未准入原因", ""]
    lines += [f"- {reason}" for reason in reasons] or ["- 全部预声明准入线通过。"]
    lines += [
        "", "## 数据结论", "",
        "- 当前数据足够判断 residual 是否存在可迁移信号，不需要在 v0 之前补录。",
        "- v7 已参与 posthoc 诊断，不能再作为 final holdout。模型冻结后仍需新录至少 50 个严格交点做一次性盲测。",
        "- 本工具没有独立球位真值，不能把相机 R(distance) 与轨迹/反弹/旋转模型误差唯一分离。",
        "- 未通过前不接 C++/ROS/相机/FSM/训练，也不改 actor 输入。", "",
    ]
    (args.output_dir / "review_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()), "train_balls": int(train.ball_id.nunique()),
        "train_rows": int(len(train)), "chosen": chosen, "admission": result,
        "reasons": reasons,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
