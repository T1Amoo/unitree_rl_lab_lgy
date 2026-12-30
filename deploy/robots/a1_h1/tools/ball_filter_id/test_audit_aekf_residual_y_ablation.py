from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from audit_aekf_residual_y_ablation import (
    AUDIT_SPLITS,
    AUDIT_WINDOWS,
    apply_ablation,
    development_freeze_status,
    scaled_residual,
    verify_v3_reproduction,
)


def _causal_frame() -> pd.DataFrame:
    decision = np.asarray([10.00, 10.02, 10.04, 10.06])
    horizon = np.asarray([0.18, 0.14, 0.11, 0.08])
    return pd.DataFrame(
        {
            "session": ["s"] * 4,
            "ball_uid": ["b"] * 4,
            "trace": ["s.csv"] * 4,
            "split": ["validation"] * 4,
            "track": [1] * 4,
            "gate_seq": np.arange(4),
            "decision_t": decision,
            "base_horizon_s": horizon,
            "base_pred_y": np.zeros(4),
            "base_pred_z": np.ones(4),
            "raw_filter_pred_t": decision + horizon,
            "actor_y_min": np.full(4, -0.2),
            "actor_y_max": np.full(4, 0.2),
            "actor_z_min": np.full(4, 0.8),
            "actor_z_max": np.full(4, 1.4),
            "base_available": np.ones(4, dtype=bool),
            "gate_reset_before_tick": np.zeros(4),
            "current_ball_posterior": np.ones(4),
            "state_available": np.ones(4),
            "raw_filter_projection_available": np.ones(4),
            "last_reacquired": np.zeros(4),
            "true_horizon_s": horizon,
            "truth_y": np.zeros(4),
            "truth_z": np.ones(4),
            "truth_t": decision + horizon,
            "residual_y": [0.08, -0.08, 0.08, -0.08],
            "residual_z": [0.04, 0.04, 0.04, 0.04],
            "residual_t": [0.02, 0.02, 0.02, 0.02],
        }
    )


def test_a3_removes_y_residual_before_shared_ema() -> None:
    frame = _causal_frame()
    scaled = scaled_residual(frame, "A3_y0_z075_t05__F1_ema150_tau50")
    np.testing.assert_allclose(scaled[:, 0], 0.0)
    np.testing.assert_allclose(scaled[:, 1], 0.75 * frame.residual_z)
    np.testing.assert_allclose(scaled[:, 2], 0.50 * frame.residual_t)
    output = apply_ablation(frame, "A3_y0_z075_t05__F1_ema150_tau50")
    # Physical raw y is exactly fixed AEKF y.  The shared full-target EMA may
    # subsequently smooth actor y, which is intentionally audited separately.
    np.testing.assert_allclose(output.physical_pred_y, frame.base_pred_y)


def _status_metrics() -> pd.DataFrame:
    rows = []
    columns = {
        "actor_y_ball_mae_mean": 0.03,
        "actor_z_ball_mae_mean": 0.04,
        "actor_t_ball_mae_mean": 0.015,
        "actor_y_tick_abs_p95": 0.07,
        "actor_z_tick_abs_p95": 0.09,
        "actor_t_tick_abs_p95": 0.03,
        "actor_false_yz_ball_equal_pct": 2.0,
        "jump_continuous_tick_p95_m": 0.05,
        "actor_clamp_any_pct": 0.0,
    }
    for split in AUDIT_SPLITS:
        for window in AUDIT_WINDOWS:
            rows.append({"candidate": "fixed_aekf", "fold": split, "window": window, **columns})
            rows.append(
                {
                    "candidate": "A3_y0_z075_t05__F1_ema150_tau50",
                    "fold": split,
                    "window": window,
                    **columns,
                }
            )
    return pd.DataFrame(rows)


def test_status_is_never_go_and_fails_any_old_split_regression() -> None:
    metrics = _status_metrics()
    status, reasons = development_freeze_status(metrics)
    assert status == "DEVELOPMENT-FREEZE-CANDIDATE"
    assert not reasons
    mask = (
        metrics.candidate.eq("A3_y0_z075_t05__F1_ema150_tau50")
        & metrics.fold.eq("validation")
        & metrics.window.eq("100_200ms")
    )
    metrics.loc[mask, "actor_y_ball_mae_mean"] = 0.04
    status, reasons = development_freeze_status(metrics)
    assert status == "NO-GO"
    assert any("validation/100_200ms" in reason for reason in reasons)


def test_v3_reproduction_checks_exact_decision_keys(tmp_path: Path) -> None:
    actual = pd.DataFrame(
        {
            "trace": ["a.csv"], "track": [1], "gate_seq": [2],
            "pred_y": [0.1], "pred_z": [1.1], "pred_t": [10.2],
        }
    )
    reference = actual.copy()
    reference.to_csv(tmp_path / "selected_profile_ledger.csv", index=False)
    result = verify_v3_reproduction(actual, tmp_path)
    assert result["rows"] == 1
    assert result["max_abs_y"] == 0.0

