#!/usr/bin/env python3
"""Offline uncertainty audit for frozen effective-table-bounce labels.

The input is an immutable artifact produced by ``fit_effective_table_bounce``.
For every accepted trajectory this tool removes one raw camera frame at a time
and refits the shared-contact ODE.  It then reports how much the effective
horizontal retention proxy moves.  The future, post-bounce frames remain label
construction data only; no candidate feature or model is fitted here.

The constant baseline interval is a hierarchical session-cluster bootstrap
using *train sessions only*.  Development validation and posthoc (including
v7) data never affect that interval or any threshold.  This tool cannot turn a
failed source artifact into a GO: admission is the conjunction of the frozen
source decision and the new uncertainty gates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd

from effective_table_bounce_ode import BounceFitConfig, fit_table_bounce
from fit_aekf_shadow import _dataset_identity, _prepare_output_dir, load_trace
from fit_effective_table_bounce import (
    MODEL_BOUNDS,
    _horizontal_mapping,
    _physics_for_path,
)


@dataclass(frozen=True)
class JackknifeThresholds:
    """Pre-registered stability gates for one accepted ODE label."""

    minimum_success_fraction: float = 0.80
    maximum_p90_abs_ch_delta: float = 0.030
    maximum_ch_p05_p95_width: float = 0.080
    maximum_p90_event_time_delta_s: float = 0.005
    maximum_p90_contact_position_delta_m: float = 0.020
    maximum_turn_angle_deg: float = 10.0
    maximum_perpendicular_residual_mps: float = 0.35
    maximum_axis_rmse_x_m: float = 0.020
    maximum_axis_rmse_y_m: float = 0.008
    maximum_axis_rmse_z_m: float = 0.012


@dataclass(frozen=True)
class JackknifeTask:
    path: str
    split: str
    session: str
    track: int
    full_effective_ch: float
    full_bounce_time_s: float
    full_bounce_position_m: tuple[float, float, float]
    bounce_seed_source_t: float
    table_z_m: float
    table_x_min_m: float
    table_x_max_m: float
    table_y_min_m: float
    table_y_max_m: float
    gravity: float
    drag_k: float
    pre_times_s: np.ndarray
    pre_positions_m: np.ndarray
    post_times_s: np.ndarray
    post_positions_m: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fit_config(task: JackknifeTask) -> BounceFitConfig:
    # Match the source label contract.  The source windows contain at least
    # seven observations per side in the audited artifact, so deleting one
    # frame still stays above these original minimums.
    return BounceFitConfig(
        gravity=task.gravity,
        drag_k=task.drag_k,
        rk4_max_step_s=0.004,
        min_side_samples=5,
        min_side_span_s=0.080,
        max_fit_rmse_m=0.035,
    )


def _one_delete_fit(
    task: JackknifeTask,
    side: str,
    delete_index: int,
    thresholds: JackknifeThresholds,
) -> dict[str, object]:
    pre_mask = np.ones(len(task.pre_times_s), dtype=bool)
    post_mask = np.ones(len(task.post_times_s), dtype=bool)
    if side == "pre":
        pre_mask[delete_index] = False
        deleted_source_t = float(task.pre_times_s[delete_index])
    elif side == "post":
        post_mask[delete_index] = False
        deleted_source_t = float(task.post_times_s[delete_index])
    else:
        raise ValueError(f"unknown jackknife side: {side}")
    base = {
        "path": task.path,
        "split": task.split,
        "session": task.session,
        "track": task.track,
        "deleted_side": side,
        "deleted_index": delete_index,
        "deleted_source_t": deleted_source_t,
    }
    try:
        result = fit_table_bounce(
            task.pre_times_s[pre_mask],
            task.pre_positions_m[pre_mask],
            task.post_times_s[post_mask],
            task.post_positions_m[post_mask],
            seed_t_s=task.bounce_seed_source_t,
            table_z_m=task.table_z_m,
            config=_fit_config(task),
        )
    except (ValueError, FloatingPointError) as exc:
        return {**base, "success": 0.0, "reason": "fit_input", "detail": str(exc)}
    if not result.success:
        return {
            **base,
            "success": 0.0,
            "reason": "fit_quality",
            "detail": result.message,
            "total_rmse_m": result.total_rmse_m,
        }
    reduced_pre_t = task.pre_times_s[pre_mask]
    reduced_post_t = task.post_times_s[post_mask]
    lower_event_bound = float(reduced_pre_t[-1] + 1.0e-6)
    upper_event_bound = float(reduced_post_t[0] - 1.0e-6)
    event_bound_slack_s = min(
        result.bounce_time_s - lower_event_bound,
        upper_event_bound - result.bounce_time_s,
    )
    if event_bound_slack_s < 0.005:
        return {
            **base,
            "success": 0.0,
            "reason": "event_bound_slack",
            "event_bound_slack_s": event_bound_slack_s,
        }
    bounce_x, bounce_y = map(float, result.bounce_position_m[:2])
    if not (
        task.table_x_min_m <= bounce_x <= min(task.table_x_max_m, 0.0)
        and task.table_y_min_m <= bounce_y <= task.table_y_max_m
    ):
        return {
            **base,
            "success": 0.0,
            "reason": "contact_xy_bounds",
            "bounce_x": bounce_x,
            "bounce_y": bounce_y,
        }
    pre_axis = np.asarray(result.pre_axis_rmse_m, dtype=float)
    post_axis = np.asarray(result.post_axis_rmse_m, dtype=float)
    axis_limit = np.asarray(
        [
            thresholds.maximum_axis_rmse_x_m,
            thresholds.maximum_axis_rmse_y_m,
            thresholds.maximum_axis_rmse_z_m,
        ],
        dtype=float,
    )
    if np.any(pre_axis > axis_limit) or np.any(post_axis > axis_limit):
        return {
            **base,
            "success": 0.0,
            "reason": "axis_rmse",
            "pre_axis_rmse_m": pre_axis.tolist(),
            "post_axis_rmse_m": post_axis.tolist(),
        }
    vx_pre, vy_pre, vz_pre = map(float, result.velocity_pre_mps)
    vx_post, _vy_post, vz_post = map(float, result.velocity_post_mps)
    horizontal_speed_pre = math.hypot(vx_pre, vy_pre)
    if not (
        horizontal_speed_pre >= 1.2
        and -8.5 <= vx_pre <= -0.8
        and -8.5 <= vx_post <= -0.3
        and vz_pre <= -0.5
        and vz_post >= 0.4
    ):
        return {
            **base,
            "success": 0.0,
            "reason": "velocity_range",
            "horizontal_speed_pre_mps": horizontal_speed_pre,
            "vx_pre_mps": vx_pre,
            "vx_post_mps": vx_post,
            "vz_pre_mps": vz_pre,
            "vz_post_mps": vz_post,
        }
    effective_ch, turn_angle_deg, perpendicular_residual = _horizontal_mapping(
        result.velocity_pre_mps[:2], result.velocity_post_mps[:2]
    )
    if not MODEL_BOUNDS[0] <= effective_ch <= MODEL_BOUNDS[1]:
        return {
            **base,
            "success": 0.0,
            "reason": "retention_range",
            "effective_ch": effective_ch,
        }
    if (
        turn_angle_deg > thresholds.maximum_turn_angle_deg
        or perpendicular_residual > thresholds.maximum_perpendicular_residual_mps
    ):
        return {
            **base,
            "success": 0.0,
            "reason": "scalar_adequacy",
            "effective_ch": effective_ch,
            "turn_angle_deg": turn_angle_deg,
            "perpendicular_residual_mps": perpendicular_residual,
        }
    full_position = np.asarray(task.full_bounce_position_m, dtype=float)
    position_delta = float(np.linalg.norm(result.bounce_position_m - full_position))
    return {
        **base,
        "success": 1.0,
        "reason": "ok",
        "effective_ch": effective_ch,
        "effective_ch_delta": effective_ch - task.full_effective_ch,
        "absolute_effective_ch_delta": abs(effective_ch - task.full_effective_ch),
        "bounce_time_delta_s": result.bounce_time_s - task.full_bounce_time_s,
        "absolute_bounce_time_delta_s": abs(
            result.bounce_time_s - task.full_bounce_time_s
        ),
        "bounce_position_delta_m": position_delta,
        "event_bound_slack_s": event_bound_slack_s,
        "turn_angle_deg": turn_angle_deg,
        "perpendicular_residual_mps": perpendicular_residual,
        "total_rmse_m": result.total_rmse_m,
    }


def jackknife_task(
    task: JackknifeTask,
    thresholds: JackknifeThresholds = JackknifeThresholds(),
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Delete every pre/post observation once and summarize one trajectory."""

    rows = [
        _one_delete_fit(task, side, index, thresholds)
        for side, count in (
            ("pre", len(task.pre_times_s)),
            ("post", len(task.post_times_s)),
        )
        for index in range(count)
    ]
    frame = pd.DataFrame(rows)
    successful = frame[frame.success.gt(0.5)].copy()
    total = int(len(frame))
    count = int(len(successful))
    success_fraction = count / total if total else 0.0
    base: dict[str, object] = {
        "path": task.path,
        "split": task.split,
        "session": task.session,
        "track": task.track,
        "full_effective_ch": task.full_effective_ch,
        "jackknife_total": total,
        "jackknife_successful": count,
        "jackknife_success_fraction": success_fraction,
    }
    if successful.empty:
        return frame, {
            **base,
            "label_stability_pass": 0.0,
            "label_stability_reason": "no_successful_delete_one_fit",
        }
    ch = successful.effective_ch.to_numpy(float)
    abs_ch_delta = successful.absolute_effective_ch_delta.to_numpy(float)
    p05, p95 = np.percentile(ch, [5.0, 95.0])
    p90_abs_ch = float(np.percentile(abs_ch_delta, 90.0))
    p90_event = float(
        np.percentile(successful.absolute_bounce_time_delta_s.to_numpy(float), 90.0)
    )
    p90_position = float(
        np.percentile(successful.bounce_position_delta_m.to_numpy(float), 90.0)
    )
    conditions = {
        "success_fraction": success_fraction >= thresholds.minimum_success_fraction,
        "p90_abs_ch_delta": p90_abs_ch <= thresholds.maximum_p90_abs_ch_delta,
        "ch_p05_p95_width": (p95 - p05) <= thresholds.maximum_ch_p05_p95_width,
        "p90_event_time_delta": (
            p90_event <= thresholds.maximum_p90_event_time_delta_s
        ),
        "p90_contact_position_delta": (
            p90_position <= thresholds.maximum_p90_contact_position_delta_m
        ),
    }
    failed = [name for name, passed in conditions.items() if not passed]
    return frame, {
        **base,
        "jackknife_ch_mean": float(np.mean(ch)),
        "jackknife_ch_std": float(np.std(ch)),
        "jackknife_ch_p05": float(p05),
        "jackknife_ch_median": float(np.median(ch)),
        "jackknife_ch_p95": float(p95),
        "jackknife_ch_p05_p95_width": float(p95 - p05),
        "jackknife_p90_abs_ch_delta": p90_abs_ch,
        "jackknife_max_abs_ch_delta": float(np.max(abs_ch_delta)),
        "jackknife_p90_abs_event_time_delta_s": p90_event,
        "jackknife_p90_contact_position_delta_m": p90_position,
        "label_stability_pass": float(all(conditions.values())),
        "label_stability_reason": "ok" if not failed else ",".join(failed),
    }


def _jackknife_job(
    task: JackknifeTask,
) -> tuple[pd.DataFrame, dict[str, object]]:
    return jackknife_task(task)


def session_cluster_bootstrap(
    labels: pd.DataFrame,
    *,
    seed: int,
    repetitions: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Hierarchical train-session bootstrap for the constant median baseline.

    Sessions are sampled first; tracks are then sampled within each selected
    session.  Validation/posthoc rows are rejected rather than silently used.
    """

    if repetitions < 200:
        raise ValueError("session bootstrap requires at least 200 repetitions")
    if not labels.split.eq("train").all():
        raise ValueError("session bootstrap accepts train rows only")
    sessions = sorted(labels.session.unique())
    if not sessions:
        raise ValueError("session bootstrap needs at least one train session")
    values = {
        session: labels.loc[
            labels.session.eq(session), "full_effective_ch"
        ].to_numpy(float)
        for session in sessions
    }
    if any(len(item) == 0 for item in values.values()):
        raise ValueError("empty train session in session bootstrap")
    rng = np.random.default_rng(seed)
    draws: list[dict[str, object]] = []
    for repetition in range(repetitions):
        sampled_sessions = rng.choice(sessions, size=len(sessions), replace=True)
        samples: list[np.ndarray] = []
        for session in sampled_sessions:
            cluster = values[str(session)]
            samples.append(rng.choice(cluster, size=len(cluster), replace=True))
        baseline = float(np.median(np.concatenate(samples)))
        draws.append(
            {
                "repetition": repetition,
                "constant_median": baseline,
                "sampled_sessions": "|".join(map(str, sampled_sessions)),
            }
        )
    frame = pd.DataFrame(draws)
    median_values = frame.constant_median.to_numpy(float)
    low, high = np.percentile(median_values, [2.5, 97.5])
    return frame, {
        "seed": seed,
        "repetitions": repetitions,
        "train_sessions": len(sessions),
        "train_labels": int(len(labels)),
        "point_estimate": float(np.median(labels.full_effective_ch.to_numpy(float))),
        "bootstrap_mean": float(np.mean(median_values)),
        "bootstrap_std": float(np.std(median_values)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "ci95_width": float(high - low),
    }


def _build_tasks(
    labels: pd.DataFrame,
    datasets: Iterable[dict[str, object]],
) -> list[JackknifeTask]:
    tasks: list[JackknifeTask] = []
    for dataset in datasets:
        path = Path(str(dataset["path"]))
        identity = _dataset_identity(path)
        if identity["sha256"] != dataset["sha256"]:
            raise ValueError(f"dataset hash drift: {path}")
        split = str(dataset["split"])
        physics = _physics_for_path(path)
        trace = load_trace(path, split, physics)
        current = labels[
            labels.path.eq(str(path.resolve())) & labels.split.eq(split)
        ]
        for row in current.itertuples(index=False):
            group = trace.groups[int(row.track)].sort_values("source_s")
            relative = group.source_s - float(row.bounce_seed_source_t)
            pre = group[(relative >= -0.160) & (relative <= -0.020)]
            post = group[(relative >= 0.020) & (relative <= 0.180)]
            if len(pre) != int(row.pre_samples) or len(post) != int(row.post_samples):
                raise ValueError(
                    f"source window drift: {path.name} track={int(row.track)}"
                )
            tasks.append(
                JackknifeTask(
                    path=str(path.resolve()),
                    split=split,
                    session=str(row.session),
                    track=int(row.track),
                    full_effective_ch=float(row.effective_ch),
                    full_bounce_time_s=float(row.bounce_source_t),
                    full_bounce_position_m=(
                        float(row.bounce_fit_x),
                        float(row.bounce_fit_y),
                        float(row.bounce_fit_z),
                    ),
                    bounce_seed_source_t=float(row.bounce_seed_source_t),
                    table_z_m=physics.table_z,
                    table_x_min_m=physics.table_x_min,
                    table_x_max_m=physics.table_x_max,
                    table_y_min_m=physics.table_y_min,
                    table_y_max_m=physics.table_y_max,
                    gravity=physics.gravity,
                    drag_k=physics.drag_k,
                    pre_times_s=pre.source_s.to_numpy(float),
                    pre_positions_m=pre[["x", "y", "z"]].to_numpy(float),
                    post_times_s=post.source_s.to_numpy(float),
                    post_positions_m=post[["x", "y", "z"]].to_numpy(float),
                )
            )
    return tasks


def _split_stability(label_uncertainty: pd.DataFrame) -> dict[str, object]:
    output: dict[str, object] = {}
    for split in ("train", "validation", "posthoc"):
        current = label_uncertainty[
            label_uncertainty.split.eq(split)
            & label_uncertainty.scalar_adequate.gt(0.5)
        ]
        if current.empty:
            output[split] = {"n": 0}
            continue
        per_session = []
        for session, group in current.groupby("session", sort=True):
            per_session.append(
                {
                    "session": session,
                    "n": int(len(group)),
                    "stable": int(group.label_stability_pass.gt(0.5).sum()),
                    "stable_fraction": float(
                        group.label_stability_pass.gt(0.5).mean()
                    ),
                }
            )
        output[split] = {
            "n": int(len(current)),
            "stable": int(current.label_stability_pass.gt(0.5).sum()),
            "stable_fraction": float(current.label_stability_pass.gt(0.5).mean()),
            "sessions": per_session,
        }
    return output


def _report(metrics: dict[str, object]) -> str:
    stability = metrics["stability"]
    bootstrap = metrics["constant_baseline_bootstrap"]
    admission = metrics["admission"]
    lines = [
        "# Effective Ch 标签不确定度审计",
        "",
        f"标签不确定度门：**{'PASS' if admission['label_uncertainty_gate_pass'] else 'NO-GO'}**；"
        f"系统准入：**{'GO' if admission['system_admitted'] else 'NO-GO'}**。",
        "每条标签逐帧 delete-one 后重新拟合共享接触 ODE；v7 只作 posthoc，",
        "不参与阈值、常数基线 bootstrap 或任何选型。",
        "",
        "## 标签稳定性",
        "",
        "| split | scalar labels | stable | fraction |",
        "|---|---:|---:|---:|",
    ]
    for split in ("train", "validation", "posthoc"):
        item = stability[split]
        if item["n"]:
            lines.append(
                f"| {split} | {item['n']} | {item['stable']} | "
                f"{100.0 * item['stable_fraction']:.1f}% |"
            )
        else:
            lines.append(f"| {split} | 0 | 0 | n/a |")
    lines.extend(
        [
            "",
            "单标签门：delete-one 成功率至少 80%，Ch 绝对偏差 P90 不超过 0.03，",
            "Ch 的 P05--P95 宽度不超过 0.08，事件时刻绝对偏差 P90 不超过 5ms，",
            "共享接触位置偏差 P90 不超过 20mm。",
            "",
            "## Train-only session-cluster 常数基线",
            "",
            f"稳定 train 标签的常数中位数为 `{bootstrap['point_estimate']:.4f}`，"
            f"hierarchical session bootstrap 95% 区间 "
            f"`[{bootstrap['ci95_low']:.4f}, {bootstrap['ci95_high']:.4f}]`。",
            "该区间没有使用 validation 或 posthoc；只有两个 train 会话，因此不能作为正向准入证据。",
            "",
            "## 阻断项",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in admission["blockers"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bootstrap-seed", type=int, default=20260811)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("--workers must be in [1, 4]")
    source = args.source_artifact.resolve()
    required = [
        source / "dataset_manifest.json",
        source / "effective_ch_labels.csv",
        source / "metrics.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing source artifact files: {missing}")
    source_manifest = json.loads((source / "dataset_manifest.json").read_text())
    if source_manifest.get("schema") != "a1_effective_table_bounce_ode_feasibility_v2":
        raise ValueError(
            "uncertainty audit requires authoritative source schema "
            "a1_effective_table_bounce_ode_feasibility_v2"
        )
    source_metrics = json.loads((source / "metrics.json").read_text())
    labels = pd.read_csv(source / "effective_ch_labels.csv")
    tasks = _build_tasks(labels, source_manifest["datasets"])

    if args.workers == 1:
        results = map(_jackknife_job, tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        results = executor.map(_jackknife_job, tasks)
    detail_parts: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    try:
        for index, (detail, summary) in enumerate(results, start=1):
            detail_parts.append(detail)
            summaries.append(summary)
            if index % 20 == 0 or index == len(tasks):
                print(f"[jackknife] {index}/{len(tasks)}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    detail = pd.concat(detail_parts, ignore_index=True)
    uncertainty = pd.DataFrame(summaries).merge(
        labels[
            ["path", "split", "session", "track", "scalar_adequate"]
        ],
        on=["path", "split", "session", "track"],
        how="left",
        validate="one_to_one",
    )
    stability = _split_stability(uncertainty)
    stable_train = uncertainty[
        uncertainty.split.eq("train")
        & uncertainty.scalar_adequate.gt(0.5)
        & uncertainty.label_stability_pass.gt(0.5)
    ].reset_index(drop=True)
    if stable_train.empty:
        raise ValueError("no stable train labels for constant baseline bootstrap")
    bootstrap_draws, bootstrap_summary = session_cluster_bootstrap(
        stable_train,
        seed=args.bootstrap_seed,
        repetitions=args.bootstrap_repetitions,
    )

    train_stability = stability["train"]
    validation_stability = stability["validation"]
    sample_gate = source_metrics["predictability"]["sample_gate"]
    uncertainty_gate_pass = bool(
        train_stability["stable"] >= sample_gate["required_train_scalar_suitable"]
        and len(train_stability["sessions"]) >= sample_gate["required_train_sessions"]
        and validation_stability["stable"]
        >= sample_gate["required_validation_scalar_suitable"]
        and len(validation_stability["sessions"])
        >= sample_gate["required_validation_sessions"]
        and train_stability["stable_fraction"] >= 0.80
        and validation_stability["stable_fraction"] >= 0.80
        and all(
            item["stable_fraction"] >= 0.70
            for item in [
                *train_stability["sessions"],
                *validation_stability["sessions"],
            ]
        )
        and bootstrap_summary["ci95_width"] <= 0.080
    )
    source_admitted = bool(source_metrics["predictability"]["overall_admitted"])
    effective_ch_artifact_admitted = bool(source_admitted and uncertainty_gate_pass)
    # This audit intentionally cannot attest the online/downstream/final-holdout
    # gates.  Keep system admission false instead of printing GO next to known
    # unresolved blockers.
    external_system_gates_pass = False
    system_admitted = bool(
        effective_ch_artifact_admitted and external_system_gates_pass
    )
    blockers: list[str] = []
    if not source_admitted:
        blockers.append("source effective-Ch predictability artifact is NO-GO")
    if not uncertainty_gate_pass:
        blockers.append(
            "label stability/sample/session/bootstrap uncertainty gate is not satisfied"
        )
    blockers.extend(
        [
            "pre-only features are still oracle-window proxies, not online AEKF-prior replay",
            "frozen downstream gate/actor AEKF replay has not passed",
            "a fresh post-freeze final holdout is still required",
        ]
    )
    metrics = {
        "stability": stability,
        "constant_baseline_bootstrap": bootstrap_summary,
        "admission": {
            "source_artifact_admitted": source_admitted,
            "label_uncertainty_gate_pass": uncertainty_gate_pass,
            "effective_ch_artifact_admitted": effective_ch_artifact_admitted,
            "external_system_gates_pass": external_system_gates_pass,
            "system_admitted": system_admitted,
            "blockers": blockers,
        },
    }

    script_dir = Path(__file__).resolve().parent
    code_files = [
        Path(__file__).resolve(),
        script_dir / "effective_table_bounce_ode.py",
        script_dir / "fit_effective_table_bounce.py",
        script_dir / "fit_aekf_shadow.py",
    ]
    manifest = {
        "schema": "a1_effective_table_bounce_uncertainty_v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "purpose": "offline delete-one label uncertainty and train-only session-cluster baseline",
        "source_artifact": str(source),
        "source_artifact_files": {
            path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for path in required
        },
        "code_files": {
            str(path): {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for path in code_files
        },
        "jackknife_thresholds": asdict(JackknifeThresholds()),
        "split_contract": {
            "train": "label stability gate and session-cluster bootstrap",
            "validation": "label stability gate only; never bootstrap or selection",
            "posthoc": "report only; never gate, bootstrap, selection, or admission",
        },
        "bootstrap": {
            "seed": args.bootstrap_seed,
            "repetitions": args.bootstrap_repetitions,
            "method": "sample train sessions, then tracks within sampled session, with replacement",
        },
        "datasets": source_manifest["datasets"],
    }

    _prepare_output_dir(args.output_dir)
    detail.to_csv(args.output_dir / "jackknife_fits.csv", index=False)
    uncertainty.to_csv(args.output_dir / "label_uncertainty.csv", index=False)
    bootstrap_draws.to_csv(
        args.output_dir / "train_session_cluster_bootstrap.csv", index=False
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "report.md").write_text(_report(metrics), encoding="utf-8")
    print(f"[done] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
