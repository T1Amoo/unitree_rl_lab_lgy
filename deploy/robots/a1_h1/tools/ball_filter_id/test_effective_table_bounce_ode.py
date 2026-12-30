#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from effective_table_bounce_ode import (
    DEFAULT_DRAG_K,
    BounceFitConfig,
    fit_drag_sensitivity,
    fit_table_bounce,
    rk4_propagate,
)


def _synthetic_bounce(
    *,
    drag_k: float = DEFAULT_DRAG_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    bounce_t = 12.5
    bounce_position = np.array([0.15, -0.07, 0.78])
    velocity_pre = np.array([-3.6, 0.32, -2.0])
    velocity_post = np.array([-2.65, 0.22, 2.25])
    pre_t = bounce_t + np.array([-0.15, -0.12, -0.09, -0.06, -0.03])
    post_t = bounce_t + np.array([0.025, 0.055, 0.085, 0.12, 0.16])
    pre_state = np.r_[bounce_position, velocity_pre]
    post_state = np.r_[bounce_position, velocity_post]
    pre_position = np.vstack(
        [rk4_propagate(pre_state, t - bounce_t, drag_k=drag_k)[:3] for t in pre_t]
    )
    post_position = np.vstack(
        [rk4_propagate(post_state, t - bounce_t, drag_k=drag_k)[:3] for t in post_t]
    )
    truth = {
        "bounce_t": bounce_t,
        "bounce_position": bounce_position,
        "velocity_pre": velocity_pre,
        "velocity_post": velocity_post,
    }
    return pre_t, pre_position, post_t, post_position, truth


class EffectiveTableBounceOdeTest(unittest.TestCase):
    def test_rk4_supports_forward_and_reverse_time(self) -> None:
        initial = np.array([0.2, -0.1, 1.3, -3.0, 0.4, 1.2])
        forward = rk4_propagate(initial, 0.13)
        recovered = rk4_propagate(forward, -0.13)
        np.testing.assert_allclose(recovered, initial, atol=2.0e-9, rtol=0.0)

    def test_joint_fit_recovers_strict_continuous_bounce(self) -> None:
        pre_t, pre_position, post_t, post_position, truth = _synthetic_bounce()
        result = fit_table_bounce(
            pre_t,
            pre_position,
            post_t,
            post_position,
            seed_t_s=float(truth["bounce_t"]) + 0.004,
            table_z_m=0.78,
        )
        self.assertTrue(result.success, result.message)
        self.assertAlmostEqual(result.bounce_time_s, float(truth["bounce_t"]), delta=2e-4)
        np.testing.assert_allclose(
            result.bounce_position_m, truth["bounce_position"], atol=5e-4, rtol=0.0
        )
        np.testing.assert_allclose(
            result.velocity_pre_mps, truth["velocity_pre"], atol=8e-3, rtol=0.0
        )
        np.testing.assert_allclose(
            result.velocity_post_mps, truth["velocity_post"], atol=8e-3, rtol=0.0
        )
        self.assertEqual(result.position_discontinuity_m, 0.0)
        self.assertEqual(result.table_height_error_m, 0.0)
        self.assertLess(result.total_rmse_m, 1.0e-5)

    def test_epoch_sized_source_times_do_not_freeze_event_jacobian(self) -> None:
        pre_t, pre_position, post_t, post_position, truth = _synthetic_bounce()
        epoch_offset = 1.786e9
        result = fit_table_bounce(
            pre_t + epoch_offset,
            pre_position,
            post_t + epoch_offset,
            post_position,
            seed_t_s=float(truth["bounce_t"]) + epoch_offset + 0.004,
            table_z_m=0.78,
        )
        self.assertTrue(result.success, result.message)
        self.assertAlmostEqual(
            result.bounce_time_s,
            float(truth["bounce_t"]) + epoch_offset,
            delta=3e-4,
        )
        np.testing.assert_allclose(
            result.velocity_pre_mps, truth["velocity_pre"], atol=8e-3, rtol=0.0
        )

    def test_robust_fit_limits_one_position_outlier(self) -> None:
        pre_t, pre_position, post_t, post_position, truth = _synthetic_bounce()
        corrupted = post_position.copy()
        corrupted[2, 1] += 0.06
        result = fit_table_bounce(
            pre_t,
            pre_position,
            post_t,
            corrupted,
            seed_t_s=float(truth["bounce_t"]),
            table_z_m=0.78,
            config=BounceFitConfig(robust_f_scale_m=0.004),
        )
        self.assertTrue(result.success, result.message)
        self.assertLess(abs(result.bounce_time_s - float(truth["bounce_t"])), 0.004)
        self.assertLess(
            np.linalg.norm(result.velocity_post_mps - truth["velocity_post"]), 0.22
        )

    def test_drag_sensitivity_fixes_requested_coefficients(self) -> None:
        pre_t, pre_position, post_t, post_position, truth = _synthetic_bounce()
        results = fit_drag_sensitivity(
            pre_t,
            pre_position,
            post_t,
            post_position,
            seed_t_s=float(truth["bounce_t"]),
            table_z_m=0.78,
        )
        self.assertEqual(set(results), {0.8, 1.0, 1.2})
        for factor, result in results.items():
            self.assertAlmostEqual(result.drag_k, DEFAULT_DRAG_K * factor)
            self.assertTrue(result.optimizer_success, result.message)
        self.assertLess(
            results[1.0].total_rmse_m,
            min(results[0.8].total_rmse_m, results[1.2].total_rmse_m),
        )

    def test_overlapping_windows_are_rejected(self) -> None:
        pre_t, pre_position, post_t, post_position, truth = _synthetic_bounce()
        with self.assertRaisesRegex(ValueError, "do not bracket"):
            fit_table_bounce(
                pre_t,
                pre_position,
                post_t - 0.2,
                post_position,
                seed_t_s=float(truth["bounce_t"]),
                table_z_m=0.78,
            )


if __name__ == "__main__":
    unittest.main()
