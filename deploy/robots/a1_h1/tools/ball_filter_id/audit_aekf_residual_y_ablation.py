#!/usr/bin/env python3
"""Validation-seen y-residual ablation for the frozen AEKF residual screen.

This is intentionally *not* a new train-LOSO selection.  It was motivated by
the old validation y regression observed after the v3 profile had already been
inspected.  The strongest possible result is therefore a development-freeze
candidate that still requires a new final holdout; this tool can never emit GO.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from screen_aekf_hit_residual import load_ledger
from screen_aekf_residual_phase_gate import (
    KEY_COLUMNS,
    _identity,
    _merge_full_residual,
    _source_hashes,
    apply_profile,
    assign_stable_ids,
    candidate_metrics,
)


PROFILE_SCALES = {
    "fixed_aekf": (0.0, 0.0, 0.0),
    "A1_y1_z075_t05__F1_ema150_tau50": (1.0, 0.75, 0.50),
    "A3_y0_z075_t05__F1_ema150_tau50": (0.0, 0.75, 0.50),
    "A4_y0_z1_t05__F1_ema150_tau50": (0.0, 1.00, 0.50),
}
AUDIT_SPLITS = ("validation", "test", "stress", "v7_posthoc")
AUDIT_WINDOWS = ("050_100ms", "100_200ms", "200_300ms", "300_400ms", "050_400ms")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scaled_residual(frame: pd.DataFrame, profile: str) -> np.ndarray:
    if profile not in PROFILE_SCALES:
        raise ValueError(f"unknown ablation profile {profile!r}")
    residual = frame[["residual_y", "residual_z", "residual_t"]].to_numpy(float)
    return residual * np.asarray(PROFILE_SCALES[profile], dtype=np.float64)


def apply_ablation(frame: pd.DataFrame, profile: str) -> pd.DataFrame:
    residual = scaled_residual(frame, profile)
    phase = "F0_none" if profile == "fixed_aekf" else "F1_ema150_tau50"
    # Scaling is already frozen above; A0 here prevents a second profile scale.
    return apply_profile(frame, residual, "A0_full", phase)


def verify_v3_reproduction(
    a1: pd.DataFrame, phase_artifact: Path, tolerance: float = 5.0e-7
) -> dict[str, float | int]:
    path = phase_artifact / "selected_profile_ledger.csv"
    reference = pd.read_csv(
        path,
        usecols=[*KEY_COLUMNS, "pred_y", "pred_z", "pred_t"],
        low_memory=False,
    ).rename(
        columns={"pred_y": "v3_pred_y", "pred_z": "v3_pred_z", "pred_t": "v3_pred_t"}
    )
    actual = a1[[*KEY_COLUMNS, "pred_y", "pred_z", "pred_t"]]
    joined = actual.merge(reference, on=KEY_COLUMNS, how="outer", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("v3 reproduction key mismatch")
    differences = {}
    for axis in ("y", "z", "t"):
        delta = np.abs(joined[f"pred_{axis}"] - joined[f"v3_pred_{axis}"]).to_numpy(float)
        finite = delta[np.isfinite(delta)]
        differences[f"max_abs_{axis}"] = float(finite.max()) if len(finite) else 0.0
        if len(finite) and float(finite.max()) > tolerance:
            raise ValueError(f"A1 does not reproduce v3 on {axis}: {finite.max()}")
    return {"rows": int(len(joined)), "tolerance": tolerance, **differences}


def development_freeze_status(
    metrics: pd.DataFrame,
    candidate: str = "A3_y0_z075_t05__F1_ema150_tau50",
) -> tuple[str, list[str]]:
    """Require conservative old-set non-regression; never return GO."""

    reasons: list[str] = []
    for split in AUDIT_SPLITS:
        for window in AUDIT_WINDOWS:
            base_rows = metrics[
                metrics.candidate.eq("fixed_aekf")
                & metrics.fold.eq(split)
                & metrics.window.eq(window)
            ]
            trial_rows = metrics[
                metrics.candidate.eq(candidate)
                & metrics.fold.eq(split)
                & metrics.window.eq(window)
            ]
            if base_rows.empty or trial_rows.empty:
                reasons.append(f"{split}/{window}: missing comparison")
                continue
            base, trial = base_rows.iloc[0], trial_rows.iloc[0]
            for column, tolerance in (
                ("actor_y_ball_mae_mean", 0.002),
                ("actor_z_ball_mae_mean", 0.002),
                ("actor_t_ball_mae_mean", 0.002),
                ("actor_y_tick_abs_p95", 0.005),
                ("actor_z_tick_abs_p95", 0.005),
                ("actor_t_tick_abs_p95", 0.005),
            ):
                if not math.isfinite(float(trial.get(column, math.nan))) or (
                    float(trial[column]) > float(base[column]) + tolerance
                ):
                    reasons.append(f"{split}/{window}: {column} regressed")
            if float(trial.actor_false_yz_ball_equal_pct) > float(base.actor_false_yz_ball_equal_pct) + 1.0e-9:
                reasons.append(f"{split}/{window}: false-yz regressed")
            if float(trial.jump_continuous_tick_p95_m) > float(base.jump_continuous_tick_p95_m) + 1.0e-9:
                reasons.append(f"{split}/{window}: continuous jump regressed")
            if float(trial.actor_clamp_any_pct) > float(base.actor_clamp_any_pct) + 2.0:
                reasons.append(f"{split}/{window}: clamp saturation regressed by >2 pp")
    status = "DEVELOPMENT-FREEZE-CANDIDATE" if not reasons else "NO-GO"
    return status, reasons


def _load_full(residual_artifact: Path) -> tuple[pd.DataFrame, dict[str, object], list[Path]]:
    manifest = json.loads((residual_artifact / "dataset_manifest.json").read_text())
    inputs = [Path(item["path"]) for item in manifest["inputs"]]
    v6_path = next(path for path in inputs if "v6" in path.parent.name)
    parts = [assign_stable_ids(load_ledger(v6_path, "v6"), _source_hashes(v6_path))]
    for path in inputs:
        if path == v6_path:
            continue
        posthoc = assign_stable_ids(load_ledger(path, "v7_posthoc"), _source_hashes(path))
        if set(posthoc.split.unique()) != {"posthoc"}:
            raise ValueError("v7 input must remain posthoc-only")
        posthoc["split"] = "v7_posthoc"
        parts.append(posthoc)
    full = pd.concat(parts, ignore_index=True)
    full = _merge_full_residual(
        full,
        residual_artifact / "corrected_decision_ledger.csv",
        str(manifest["chosen_by_train_loso"]),
    )
    full["fold"] = full.split.astype(str)
    return full, manifest, inputs


def _write_report(
    output: Path,
    status: str,
    reasons: list[str],
    metrics: pd.DataFrame,
    reproduction: dict[str, float | int],
) -> None:
    lines = [
        "# AEKF residual y 轴最小安全消融",
        "",
        f"结论：**{status}**。即便通过，本工具也只允许标记 development freeze candidate，必须使用全新 final holdout，绝不代表 GO/上线准入。",
        "",
        "本消融是在已经看过旧 validation 的 y 回退后提出，因此 A3/A4 不是 train-session LOSO winner；old validation/test/stress/v7 只能做开发集安全筛查。",
        "",
        f"v3 A1 复现：{reproduction}",
        "",
        "## 100--200 ms actor 输出",
        "",
        "| split | profile | y ball-MAE cm | z ball-MAE cm | t ball-MAE ms | y tick-P95 cm | z tick-P95 cm | t tick-P95 ms | jump cm | clamp % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary = metrics[metrics.window.eq("100_200ms")]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.fold} | {row.candidate} | {100*row.actor_y_ball_mae_mean:.2f} | "
            f"{100*row.actor_z_ball_mae_mean:.2f} | {1000*row.actor_t_ball_mae_mean:.1f} | "
            f"{100*row.actor_y_tick_abs_p95:.2f} | {100*row.actor_z_tick_abs_p95:.2f} | "
            f"{1000*row.actor_t_tick_abs_p95:.1f} | {100*row.jump_continuous_tick_p95_m:.2f} | "
            f"{row.actor_clamp_any_pct:.2f} |"
        )
    lines += ["", "## A3 未通过项", ""]
    lines += [f"- {reason}" for reason in reasons] or [
        "- 旧开发集全部预声明 non-regression 门槛通过；下一步只能冻结后采集全新 final holdout。"
    ]
    lines += [
        "",
        "## 审计边界",
        "",
        "- A1=(1,0.75,0.5)，A3=(0,0.75,0.5)，A4=(0,1,0.5)；三者使用同一个 150ms/tau50ms 因果完整目标 EMA。",
        "- `true_horizon_s` 只用于报告分窗；执行逻辑继续只用 base horizon 与 causal ledger reset。",
        "- metrics.csv 同时包含 `physical_raw_*`、最终 `actor_*`、连续/all/100ms/reacquire jump 和 clamp 饱和率。",
        "- 本工具不修改 residual v2/v3、在线 C++、ROS、相机、FSM、机器人、云端或训练。",
    ]
    (output / "review_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual-artifact", type=Path, required=True)
    parser.add_argument("--phase-artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    residual_artifact = args.residual_artifact.resolve()
    phase_artifact = args.phase_artifact.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    phase_manifest = json.loads((phase_artifact / "dataset_manifest.json").read_text())
    if phase_manifest.get("selected") != "A1_y1_z075_t05__F1_ema150_tau50":
        raise ValueError("phase artifact is not the declared v3 A1+EMA freeze")
    full, residual_manifest, input_ledgers = _load_full(residual_artifact)
    profile_frames: dict[str, pd.DataFrame] = {
        profile: apply_ablation(full, profile) for profile in PROFILE_SCALES
    }
    reproduction = verify_v3_reproduction(
        profile_frames["A1_y1_z075_t05__F1_ema150_tau50"], phase_artifact
    )
    metric_parts = [
        candidate_metrics(frame, profile) for profile, frame in profile_frames.items()
    ]
    metrics = pd.concat(metric_parts, ignore_index=True)
    status, reasons = development_freeze_status(metrics)

    output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    profile_frames["A3_y0_z075_t05__F1_ema150_tau50"][[
        "trace", "split", "track", "gate_seq", "decision_t", "ball_uid",
        "base_horizon_s", "base_available", "causal_reset", "physical_pred_y",
        "physical_pred_z", "physical_pred_t", "pred_y", "pred_z", "pred_t",
        "delivered_delta_y", "delivered_delta_z", "delivered_delta_t",
        "clamp_y", "clamp_z", "clamp_t",
    ]].to_csv(output / "a3_decision_ledger.csv", index=False)
    manifest = {
        "schema": "a1_aekf_residual_y_ablation_v1",
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "purpose": "validation-seen development ablation only; never a LOSO winner, final admission, or GO",
        "profiles": {name: list(scale) for name, scale in PROFILE_SCALES.items()},
        "phase": "enter base_horizon<=0.150s once; causal EMA full actor target with tau=0.050s",
        "selection_contamination": "A3/A4 were proposed after observing old validation y regression",
        "status": status,
        "status_upper_bound": "DEVELOPMENT-FREEZE-CANDIDATE; final holdout required",
        "reasons": reasons,
        "v3_reproduction": reproduction,
        "residual_artifact": _identity(residual_artifact / "dataset_manifest.json"),
        "phase_artifact": _identity(phase_artifact / "dataset_manifest.json"),
        "phase_selected_ledger": _identity(phase_artifact / "selected_profile_ledger.csv"),
        "input_ledgers": [_identity(path) for path in input_ledgers],
        "sources": [
            _identity(Path(__file__)),
            _identity(Path(__file__).with_name("screen_aekf_residual_phase_gate.py")),
            _identity(Path(__file__).with_name("screen_aekf_hit_residual.py")),
            _identity(Path(__file__).with_name("aekf_hit_residual.py")),
        ],
        "residual_base_model": residual_manifest["chosen_by_train_loso"],
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_report(output, status, reasons, metrics, reproduction)
    print(json.dumps({"output_dir": str(output), "status": status, "reasons": reasons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
