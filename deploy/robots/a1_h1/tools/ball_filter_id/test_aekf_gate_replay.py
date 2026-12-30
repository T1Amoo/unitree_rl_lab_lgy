#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from aekf_gate_replay import ReplayBallValidityGate, ReplayGateConfig


class GateReplayTest(unittest.TestCase):
    def test_deployment_coast_is_five_dead_ticks(self) -> None:
        gate = ReplayBallValidityGate(ReplayGateConfig(hit_plane_x=-1.243))
        live = gate.update(np.array([0.0, 0.0, 1.2]), np.array([-3.0, 0.0, -1.0]))
        self.assertTrue(live.live)
        self.assertTrue(live.engaged)
        for _ in range(4):
            coast = gate.update(
                np.array([0.0, 1.0, 1.2]), np.array([-3.0, 0.0, -1.0])
            )
            self.assertFalse(coast.live)
            self.assertTrue(coast.engaged)
        stopped = gate.update(
            np.array([0.0, 1.0, 1.2]), np.array([-3.0, 0.0, -1.0])
        )
        self.assertFalse(stopped.engaged)

    def test_first_bounce_prediction_uses_cpp_horizontal_drag(self) -> None:
        position = np.array([0.0, 0.0, 1.2])
        velocity = np.array([-3.0, 0.0, -1.0])
        value = ReplayBallValidityGate.predicted_first_bounce_x(position, velocity)
        positive_roots = [
            float(root.real)
            for root in np.roots([-4.905, velocity[2], position[2] - 0.78])
            if abs(float(root.imag)) < 1.0e-12 and root.real > 0.0
        ]
        linear_x = float(position[0] + velocity[0] * max(positive_roots))
        self.assertGreater(value, linear_x)
        self.assertAlmostEqual(value, -0.605269964679159, places=12)

    def test_reset_bypasses_coast(self) -> None:
        gate = ReplayBallValidityGate(ReplayGateConfig(hit_plane_x=-1.243))
        gate.update(np.array([0.0, 0.0, 1.2]), np.array([-3.0, 0.0, -1.0]))
        gate.reset()
        stale = gate.update(np.full(3, np.nan), np.full(3, np.nan))
        self.assertFalse(stale.engaged)
        self.assertEqual(stale.reason, "nonfinite")

    def test_second_near_table_velocity_flip_is_double_bounce(self) -> None:
        gate = ReplayBallValidityGate(ReplayGateConfig(hit_plane_x=-1.243))
        down = np.array([-2.0, 0.0, -1.0])
        up = np.array([-2.0, 0.0, 1.0])
        position = np.array([-0.5, 0.0, 0.80])
        gate.update(position, down)
        first = gate.update(position, up)
        self.assertEqual(first.own_bounces, 1)
        gate.update(position, down)
        second = gate.update(position, up)
        self.assertEqual(second.own_bounces, 2)
        self.assertEqual(second.reason, "double_bounce")


if __name__ == "__main__":
    unittest.main()
