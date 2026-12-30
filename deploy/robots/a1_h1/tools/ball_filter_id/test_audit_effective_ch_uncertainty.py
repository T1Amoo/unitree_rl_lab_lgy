#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from audit_effective_ch_uncertainty import (
    JackknifeTask,
    jackknife_task,
    session_cluster_bootstrap,
)
from effective_table_bounce_ode import DEFAULT_DRAG_K, rk4_propagate


def _synthetic_task(
    *, bounce_x: float = -0.55, velocity_post_x: float = -2.7
) -> JackknifeTask:
    bounce_t = 1.786e9 + 12.5
    bounce_position = np.array([bounce_x, -0.07, 0.78])
    velocity_pre = np.array([-3.6, 0.32, -2.0])
    velocity_post = np.array([velocity_post_x, 0.24, 2.25])
    pre_t = bounce_t + np.linspace(-0.16, -0.025, 9)
    post_t = bounce_t + np.linspace(0.025, 0.17, 9)
    pre_state = np.r_[bounce_position, velocity_pre]
    post_state = np.r_[bounce_position, velocity_post]
    pre_position = np.vstack(
        [rk4_propagate(pre_state, t - bounce_t)[:3] for t in pre_t]
    )
    post_position = np.vstack(
        [rk4_propagate(post_state, t - bounce_t)[:3] for t in post_t]
    )
    return JackknifeTask(
        path="synthetic.csv",
        split="train",
        session="s0",
        track=1,
        full_effective_ch=0.75,
        full_bounce_time_s=bounce_t,
        full_bounce_position_m=tuple(bounce_position),
        bounce_seed_source_t=bounce_t + 0.004,
        table_z_m=0.78,
        table_x_min_m=-1.37,
        table_x_max_m=1.37,
        table_y_min_m=-0.7625,
        table_y_max_m=0.7625,
        gravity=9.81,
        drag_k=DEFAULT_DRAG_K,
        pre_times_s=pre_t,
        pre_positions_m=pre_position,
        post_times_s=post_t,
        post_positions_m=post_position,
    )


class EffectiveChUncertaintyTest(unittest.TestCase):
    def test_exact_epoch_trace_is_stable_under_every_delete_one_fit(self) -> None:
        detail, summary = jackknife_task(_synthetic_task())
        self.assertEqual(len(detail), 18)
        self.assertEqual(int(detail.success.sum()), 18)
        self.assertEqual(summary["label_stability_pass"], 1.0)
        self.assertLess(summary["jackknife_max_abs_ch_delta"], 2.0e-4)
        self.assertLess(summary["jackknife_p90_abs_event_time_delta_s"], 2.0e-4)

    def test_session_bootstrap_is_train_only_and_deterministic(self) -> None:
        frame = pd.DataFrame(
            {
                "split": ["train"] * 6,
                "session": ["a"] * 3 + ["b"] * 3,
                "full_effective_ch": [0.60, 0.62, 0.64, 0.76, 0.78, 0.80],
            }
        )
        first, first_summary = session_cluster_bootstrap(
            frame, seed=17, repetitions=300
        )
        second, second_summary = session_cluster_bootstrap(
            frame, seed=17, repetitions=300
        )
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first_summary, second_summary)
        self.assertLessEqual(first_summary["ci95_low"], 0.62)
        self.assertGreaterEqual(first_summary["ci95_high"], 0.78)

        invalid = frame.copy()
        invalid.loc[0, "split"] = "posthoc"
        with self.assertRaisesRegex(ValueError, "train rows only"):
            session_cluster_bootstrap(invalid, seed=17, repetitions=300)

    def test_delete_one_refit_reapplies_source_contact_and_velocity_gates(self) -> None:
        outside_detail, outside_summary = jackknife_task(
            _synthetic_task(bounce_x=0.15)
        )
        self.assertEqual(outside_summary["label_stability_pass"], 0.0)
        self.assertEqual(set(outside_detail.reason), {"contact_xy_bounds"})

        reversed_detail, reversed_summary = jackknife_task(
            _synthetic_task(velocity_post_x=2.7)
        )
        self.assertEqual(reversed_summary["label_stability_pass"], 0.0)
        self.assertEqual(set(reversed_detail.reason), {"velocity_range"})


if __name__ == "__main__":
    unittest.main()
