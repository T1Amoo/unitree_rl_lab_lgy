from __future__ import annotations

import numpy as np
import pandas as pd

from screen_aekf_residual_phase_gate import (
    ScreenConfig,
    apply_profile,
    axis_scale,
    causal_reset_mask,
    metric_row,
    smooth_taper,
)


def _frame() -> pd.DataFrame:
    decision = np.asarray([10.00, 10.02, 10.04, 10.06, 10.08])
    horizon = np.asarray([0.18, 0.14, 0.12, 0.09, 0.07])
    return pd.DataFrame(
        {
            "session": ["session-a"] * 5,
            # Changing these truth-derived identities must not reset state.
            "ball_uid": ["ball-a", "ball-a", "ball-b", "ball-b", "ball-b"],
            "track": [1, 1, 2, 2, 2],
            "gate_seq": np.arange(5),
            "decision_t": decision,
            "base_horizon_s": horizon,
            "base_pred_y": np.zeros(5),
            "base_pred_z": np.ones(5),
            "raw_filter_pred_t": decision + horizon,
            "actor_y_min": np.full(5, -0.2),
            "actor_y_max": np.full(5, 0.2),
            "actor_z_min": np.full(5, 0.8),
            "actor_z_max": np.full(5, 1.4),
            "base_available": np.ones(5, dtype=bool),
            "gate_reset_before_tick": np.zeros(5),
            "current_ball_posterior": np.ones(5),
            "state_available": np.ones(5),
            "raw_filter_projection_available": np.ones(5),
            "last_reacquired": np.zeros(5),
            "true_horizon_s": horizon,
            "truth_y": np.zeros(5),
            "truth_z": np.ones(5),
            "truth_t": decision + horizon,
        }
    )


def test_axis_and_taper_use_only_base_horizon() -> None:
    horizon = np.asarray([0.12, 0.25, 0.36])
    scale = axis_scale("A2_causal_piecewise", horizon)
    np.testing.assert_allclose(
        scale,
        [[0.25, 1.0, 0.5], [0.5, 1.0, 0.75], [0.75, 1.0, 1.0]],
    )
    taper = smooth_taper(horizon)
    assert taper[0] == 1.0
    assert 0.0 < taper[1] < 1.0
    assert taper[2] == 0.0


def test_causal_reset_ignores_track_and_ball_uid_changes() -> None:
    frame = _frame()
    reset = causal_reset_mask(frame, ScreenConfig())
    # First chronological row initializes state.  Row 2 changes both truth
    # track and ball identity but remains one uninterrupted causal stream.
    assert reset.tolist() == [True, False, False, False, False]
    frame.loc[3, "last_reacquired"] = 1.0
    assert causal_reset_mask(frame, ScreenConfig()).tolist()[3]
    frame.loc[2, "current_ball_posterior"] = 0.0
    assert causal_reset_mask(frame, ScreenConfig()).tolist()[2]


def test_ema_enters_once_and_does_not_reset_on_truth_track() -> None:
    frame = _frame()
    residual = np.column_stack(
        (np.asarray([0.00, 0.10, -0.10, 0.10, -0.10]), np.zeros(5), np.zeros(5))
    )
    output = apply_profile(frame, residual, "A0_full", "F1_ema150_tau50")
    # Entry happens on the 140 ms row and starts from its full target.
    assert abs(float(output.pred_y.iloc[1]) - 0.10) < 1.0e-12
    # The next row belongs to another truth track, but EMA state persists and
    # moves smoothly instead of jumping to -0.10.
    assert -0.10 < float(output.pred_y.iloc[2]) < 0.10


def test_lock_holds_complete_actor_target_after_100ms_crossing() -> None:
    frame = _frame()
    residual = np.column_stack(
        (np.asarray([0.00, 0.02, 0.04, 0.08, -0.08]), np.zeros(5), np.zeros(5))
    )
    output = apply_profile(frame, residual, "A0_full", "F2_lock100")
    # 90 ms is the first causal down-crossing of 100 ms.
    locked = output.loc[3, ["pred_y", "pred_z", "pred_t"]].to_numpy(float)
    np.testing.assert_allclose(
        output.loc[4, ["pred_y", "pred_z", "pred_t"]].to_numpy(float), locked
    )


def test_metrics_name_tick_p95_and_ball_window_mae_p95_separately() -> None:
    frame = _frame()
    output = apply_profile(frame, np.zeros((len(frame), 3)), "A0_full", "F0_none")
    row = metric_row(output, "050_400ms", 0.05, 0.40)
    assert "actor_y_tick_abs_p95" in row
    assert "actor_y_ball_window_mae_p95" in row
    assert "jump_continuous_tick_p95_m" in row
    assert "jump_100ms_boundary_p95_m" in row
    assert "delta_jump_tick_p95_m" in row
    assert np.isfinite(row["jump_100ms_boundary_p95_m"])
