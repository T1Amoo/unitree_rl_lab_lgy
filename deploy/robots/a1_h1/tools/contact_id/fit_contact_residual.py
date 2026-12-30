#!/usr/bin/env python3
"""Fit a small cross-session residual on top of MuJoCo contact replay.

The physical grid cannot reproduce rubber grip/spin with a scalar Coulomb
coefficient.  This tool learns only the remaining outgoing-velocity residual.
Regularization is selected by leave-one-recording-session-out validation on the
fit split; the next-day validation split is never used for model selection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = (
    "incoming_vx",
    "incoming_vy",
    "incoming_vz",
    "sim_vx",
    "sim_vy",
    "sim_vz",
    "contact_y",
    "contact_z",
)
OUTPUT_NAMES = ("delta_vx", "delta_vy", "delta_vz")
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def _vector_rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))


def _axis_rmse(error: np.ndarray) -> list[float]:
    return np.sqrt(np.mean(error**2, axis=0)).astype(float).tolist()


def _model(alpha: float) -> Pipeline:
    return Pipeline((
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--config-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    episode_payload = json.loads(args.episodes.read_text(encoding="utf-8"))
    episode_map = {row["episode_id"]: row for row in episode_payload["episodes"]}
    predictions = pd.read_csv(args.predictions)
    predictions = predictions[
        predictions.config_id.eq(args.config_id) & predictions.contact.eq(1)
    ].copy()
    if predictions.empty:
        raise RuntimeError(f"no contacting predictions for {args.config_id}")

    features: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    simulated: list[np.ndarray] = []
    observed: list[np.ndarray] = []
    splits: list[str] = []
    sessions: list[str] = []
    episode_ids: list[str] = []
    for row in predictions.itertuples(index=False):
        episode = episode_map[row.episode_id]
        incoming = np.asarray(episode["incoming_vel_at_contact_mps"], dtype=np.float64)
        contact_pos = np.asarray(episode["incoming_pos_at_contact_m"], dtype=np.float64)
        sim = np.array([row.pred_vx, row.pred_vy, row.pred_vz], dtype=np.float64)
        obs = np.array([row.obs_vx, row.obs_vy, row.obs_vz], dtype=np.float64)
        features.append(np.r_[incoming, sim, contact_pos[1:]])
        residuals.append(obs - sim)
        simulated.append(sim)
        observed.append(obs)
        splits.append(row.split)
        sessions.append(Path(episode["source_csv"]).name)
        episode_ids.append(row.episode_id)

    x = np.asarray(features)
    y = np.asarray(residuals)
    sim = np.asarray(simulated)
    obs = np.asarray(observed)
    split = np.asarray(splits)
    session = np.asarray(sessions)
    train = split == "train"
    validation = split == "validation"
    if train.sum() < 10 or validation.sum() < 3:
        raise RuntimeError("insufficient fit/validation contacts")

    cv_rows: list[dict[str, float]] = []
    for alpha in ALPHAS:
        squared_error: list[float] = []
        for held_out in np.unique(session[train]):
            fit_mask = train & (session != held_out)
            test_mask = train & (session == held_out)
            estimator = _model(alpha).fit(x[fit_mask], y[fit_mask])
            error = sim[test_mask] + estimator.predict(x[test_mask]) - obs[test_mask]
            squared_error.extend(np.sum(error**2, axis=1).tolist())
        cv_rows.append(
            {
                "alpha": alpha,
                "leave_session_out_vector_rmse": float(np.sqrt(np.mean(squared_error))),
            }
        )
    selected_alpha = min(
        cv_rows,
        key=lambda row: row["leave_session_out_vector_rmse"],
    )["alpha"]
    estimator = _model(selected_alpha).fit(x[train], y[train])
    corrected = sim + estimator.predict(x)

    metrics: dict[str, dict[str, object]] = {}
    for name, mask in (("train", train), ("validation", validation)):
        baseline_error = sim[mask] - obs[mask]
        corrected_error = corrected[mask] - obs[mask]
        metrics[name] = {
            "episodes": int(mask.sum()),
            "baseline_axis_rmse_mps": _axis_rmse(baseline_error),
            "baseline_vector_rmse_mps": _vector_rmse(baseline_error),
            "corrected_axis_rmse_mps": _axis_rmse(corrected_error),
            "corrected_vector_rmse_mps": _vector_rmse(corrected_error),
        }

    scaler: StandardScaler = estimator.named_steps["scale"]
    ridge: Ridge = estimator.named_steps["ridge"]
    artifact = {
        "schema": "a1_paddle_contact_residual_ridge_v1",
        "physical_config_id": args.config_id,
        "feature_names": FEATURE_NAMES,
        "output_names": OUTPUT_NAMES,
        "selected_alpha": selected_alpha,
        "selection": "leave-one-recording-session-out on train split",
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "ridge_coef": ridge.coef_.astype(float).tolist(),
        "ridge_intercept": ridge.intercept_.astype(float).tolist(),
        "cv": cv_rows,
        "metrics": metrics,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "residual_model.json"
    model_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    prediction_path = args.output_dir / "residual_predictions.csv"
    rows = []
    for index, episode_id in enumerate(episode_ids):
        rows.append(
            {
                "episode_id": episode_id,
                "split": split[index],
                "session": session[index],
                **{name: float(value) for name, value in zip(FEATURE_NAMES, x[index])},
                "obs_vx": float(obs[index, 0]),
                "obs_vy": float(obs[index, 1]),
                "obs_vz": float(obs[index, 2]),
                "corrected_vx": float(corrected[index, 0]),
                "corrected_vy": float(corrected[index, 1]),
                "corrected_vz": float(corrected[index, 2]),
            }
        )
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[residual] selected alpha={selected_alpha}")
    for name in ("train", "validation"):
        item = metrics[name]
        print(
            f"[residual] {name}: baseline={item['baseline_vector_rmse_mps']:.3f} "
            f"corrected={item['corrected_vector_rmse_mps']:.3f} "
            f"axis={np.round(item['corrected_axis_rmse_mps'], 3).tolist()}",
            flush=True,
        )
    print(f"[residual] model -> {model_path}")


if __name__ == "__main__":
    main()
