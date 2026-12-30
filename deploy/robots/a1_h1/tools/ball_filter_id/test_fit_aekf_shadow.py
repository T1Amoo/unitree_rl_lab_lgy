#!/usr/bin/env python3

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from fit_aekf_shadow import (
    FilterParams,
    Physics,
    ReacquireCandidate,
    _initial_state,
    _baseline_prediction_is_plausible,
    _baseline_time_with_reason,
    _latest_posterior,
    _measurement_rdiag,
    _posterior_at_gate,
    _policy_transition_between,
    _prepare_output_dir,
    _update_reacquire_candidate,
    _validate_split_paths,
    _validate_hit_plane_profiles,
    detect_causal_bounce,
    project_to_hit_plane,
    propagate,
    run_track_filter,
    truth_crossings,
)


class AekfShadowTest(unittest.TestCase):
    def test_policy_false_true_between_gate_ticks_forces_reset(self) -> None:
        policies = pd.DataFrame(
            {
                "policy_enable_seq": [1, 2],
                "policy_enable_recv_s": [1.01, 1.02],
                "policy_enable": [0.0, 1.0],
            }
        )
        transitioned, enabled = _policy_transition_between(
            policies, 1.00, 1.03, True
        )
        self.assertTrue(transitioned)
        self.assertTrue(enabled)

    def test_future_crossing_is_a_local_physical_label(self) -> None:
        physics = Physics(drag_k=0.0)
        relative_t = np.arange(0.0, 0.56, 1.0 / 60.0)
        source_t = 100.0 + relative_t
        x = 0.20 - 3.0 * relative_t
        y = -0.05 + 0.20 * relative_t
        z = 1.40 + 2.0 * relative_t - 0.5 * physics.gravity * relative_t**2
        frame = pd.DataFrame(
            {
                "source_s": source_t,
                "recv_s": source_t + 0.053,
                "x": x,
                "y": y,
                "z": z,
                "policy_enable": 1.0,
                "track": 1,
            }
        )
        truth = truth_crossings(frame, physics)
        self.assertEqual(len(truth), 1)
        crossing_dt = (0.20 - physics.hit_plane_x) / 3.0
        self.assertAlmostEqual(float(truth.iloc[0].truth_t), 100.0 + crossing_dt, places=4)
        self.assertAlmostEqual(float(truth.iloc[0].truth_y), -0.05 + 0.20 * crossing_dt, places=4)

    def test_hit_plane_projection(self) -> None:
        physics = Physics(drag_k=0.0, table_z=0.0)
        state = np.array([0.0, 0.1, 1.3, -3.0, 0.2, 1.0])
        result = project_to_hit_plane(state, 10.0, physics)
        self.assertIsNotNone(result)
        hit, hit_t = result
        expected_dt = (0.0 - physics.hit_plane_x) / 3.0
        self.assertAlmostEqual(hit_t, 10.0 + expected_dt, places=3)
        self.assertAlmostEqual(hit[1], 0.1 + 0.2 * expected_dt, places=3)

    def test_table_event_requires_xy_inside_table(self) -> None:
        physics = Physics(drag_k=0.0)
        inside = np.array([0.0, 0.0, 0.81, 0.0, 0.0, -2.0])
        outside = np.array([2.0, 0.0, 0.81, 0.0, 0.0, -2.0])
        inside_after, _, inside_bounced = propagate(inside, 0.03, physics)
        outside_after, _, outside_bounced = propagate(outside, 0.03, physics)
        self.assertTrue(inside_bounced)
        self.assertGreater(inside_after[5], 0.0)
        self.assertFalse(outside_bounced)
        self.assertLess(outside_after[5], 0.0)

    def test_receive_time_prevents_future_frame_leakage(self) -> None:
        states = pd.DataFrame(
            {
                "source_s": [1.00, 1.02],
                "recv_s": [1.05, 1.07],
                **{f"s{axis}": [float(axis), float(axis + 10)] for axis in range(6)},
            }
        )
        selected = _latest_posterior(states, 1.06)
        self.assertIsNotNone(selected)
        self.assertEqual(float(selected.s0), 0.0)

    def test_rejected_frames_do_not_refresh_posterior_freshness(self) -> None:
        states = pd.DataFrame(
            {
                "source_s": [0.99, 1.15],
                "recv_s": [1.00, 1.16],
                "last_accepted_source_s": [0.99, 0.99],
                "last_accepted_recv_s": [1.00, 1.00],
                "accepted": [1.0, 0.0],
                **{f"s{axis}": [float(axis), float(axis + 1)] for axis in range(6)},
            }
        )
        selected, reason = _posterior_at_gate(states, 1.17)
        self.assertIsNone(selected)
        self.assertEqual(reason, "stale_posterior")

    def test_two_frame_initialization_has_position_velocity_covariance(self) -> None:
        first = pd.Series({"source_s": 1.0, "x": 0.2, "y": 0.0, "z": 1.2})
        second = pd.Series({"source_s": 1.02, "x": 0.14, "y": 0.01, "z": 1.21})
        initialized = _initial_state(first, second, FilterParams(), Physics())
        self.assertIsNotNone(initialized)
        _, covariance = initialized
        self.assertGreater(covariance[0, 3], 0.0)
        self.assertGreater(covariance[2, 5], 0.0)
        np.testing.assert_allclose(covariance, covariance.T)

    def test_five_consistent_rejected_frames_reacquire_causally(self) -> None:
        physics = Physics(drag_k=0.0, table_z=0.0)
        params = FilterParams()
        candidate = ReacquireCandidate()
        dt = 0.02
        velocity0 = np.array([-3.0, 0.2, 1.0])
        outputs = []
        for index in range(5):
            t = index * dt
            position = np.array(
                [
                    0.5 + velocity0[0] * t,
                    -0.1 + velocity0[1] * t,
                    1.2 + velocity0[2] * t - 0.5 * physics.gravity * t * t,
                ]
            )
            outputs.append(
                _update_reacquire_candidate(candidate, position, t, params, physics)
            )
        self.assertTrue(all(value is None for value in outputs[:4]))
        self.assertIsNotNone(outputs[4])
        self.assertAlmostEqual(
            float(outputs[4][2]), velocity0[2] - physics.gravity * 4 * dt, delta=0.08
        )

    def test_filter_reacquires_direction_switched_track(self) -> None:
        source = np.arange(0.0, 0.18, 0.02)
        positions = [
            (0.00, 0.0, 1.20),
            (0.02, 0.0, 1.20),
            (0.50, 0.0, 1.20),
            (0.44, 0.0, 1.20),
            (0.38, 0.0, 1.19),
            (0.32, 0.0, 1.18),
            (0.26, 0.0, 1.16),
            (0.20, 0.0, 1.14),
            (0.14, 0.0, 1.11),
        ]
        frame = pd.DataFrame(
            {
                "source_s": source,
                "recv_s": source + 0.03,
                "x": [value[0] for value in positions],
                "y": [value[1] for value in positions],
                "z": [value[2] for value in positions],
            }
        )
        states, _, _, _ = run_track_filter(
            frame,
            1.0,
            FilterParams(post_event_q_vel_scale=0.25),
            Physics(),
            collect_nll=False,
        )
        reacquired = states[states.reacquired.gt(0.5)]
        self.assertEqual(len(reacquired), 1)
        self.assertLess(float(reacquired.iloc[0].s3), -1.0)
        after = states[states.source_s.gt(float(reacquired.iloc[0].source_s))]
        self.assertTrue(after.post_event_q_vel_scale_active.eq(0.25).any())

    def test_far_depth_measurement_covariance_switch(self) -> None:
        params = FilterParams(far_depth_threshold_m=1.25, far_r_cov_scale=4.0)
        near = _measurement_rdiag(params, -0.56)
        at_threshold = _measurement_rdiag(params, -0.55)
        far = _measurement_rdiag(params, -0.54)
        np.testing.assert_allclose(at_threshold, near)
        np.testing.assert_allclose(far, 4.0 * near)

    def test_baseline_causal_time_and_finite_sentinel_guard(self) -> None:
        physics = Physics()
        gate = pd.Series(
            {
                "decision_time_s": 10.0,
                "ball_message_recv_s": 10.01,
                "ball_x": -0.8,
                "ball_y": 0.0,
                "ball_z": 1.1,
                "ball_vx": -3.0,
                "ball_vy": 0.0,
                "ball_vz": 0.0,
                "gate_engaged": 1.0,
                "gate_pred_x": physics.hit_plane_x,
                "gate_pred_y": -0.03,
                "gate_pred_z": 0.228,
            }
        )
        value, reason = _baseline_time_with_reason(gate, physics)
        self.assertTrue(np.isnan(value))
        self.assertEqual(reason, "baseline_ball_state_after_decision")
        self.assertFalse(
            _baseline_prediction_is_plausible(
                gate, physics, (-0.22, 0.26), (0.84, 1.32)
            )
        )
        gate["gate_pred_z"] = 1.05
        self.assertTrue(
            _baseline_prediction_is_plausible(
                gate, physics, (-0.22, 0.26), (0.84, 1.32)
            )
        )

    def test_hit_plane_profile_and_atomic_output_guard(self) -> None:
        _validate_hit_plane_profiles(
            {"test": [Path("a1_backhand_v7_model9200.csv")]},
            -1.335682538695,
        )
        with self.assertRaisesRegex(ValueError, "hit-plane profile mismatch"):
            _validate_hit_plane_profiles(
                {"test": [Path("a1_backhand_v7_model9200.csv")]}, -1.243
            )
        with TemporaryDirectory() as root:
            target = Path(root) / "new_artifact"
            _prepare_output_dir(target)
            with self.assertRaises(FileExistsError):
                _prepare_output_dir(target)

    def test_bounce_detection_does_not_consume_future_frames(self) -> None:
        physics = Physics(drag_k=0.0)
        prefix = pd.DataFrame(
            {
                "source_s": [0.00, 0.02, 0.04],
                "recv_s": [0.03, 0.05, 0.07],
                "x": [0.00, -0.04, -0.08],
                "y": [0.00, 0.00, 0.00],
                "z": [0.82, 0.79, 0.82],
            }
        )
        first = detect_causal_bounce(prefix, physics)
        future = pd.DataFrame(
            {
                "source_s": [0.06, 0.08],
                "recv_s": [0.09, 0.11],
                "x": [5.0, -5.0],
                "y": [4.0, -4.0],
                "z": [3.0, 0.0],
            }
        )
        second = detect_causal_bounce(pd.concat([prefix, future]), physics)
        self.assertIsNotNone(first)
        self.assertEqual(first, second)

    def test_split_leakage_and_known_bad_trace_are_rejected(self) -> None:
        shared = Path("/tmp/shared.csv")
        with self.assertRaisesRegex(ValueError, "dataset leakage"):
            _validate_split_paths(
                {"train": [shared], "validation": [shared], "test": [], "stress": []}
            )
        bad = Path("/tmp/20260810/model19999_record02_clean.csv")
        with self.assertRaisesRegex(ValueError, "known bad"):
            _validate_split_paths(
                {"train": [bad], "validation": [], "test": [], "stress": []}
            )


if __name__ == "__main__":
    unittest.main()
