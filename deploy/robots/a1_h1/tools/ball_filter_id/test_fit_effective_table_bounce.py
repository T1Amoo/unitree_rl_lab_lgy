#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from fit_effective_table_bounce import _horizontal_mapping, _robust_quadratic


class EffectiveTableBounceTest(unittest.TestCase):
    def test_horizontal_mapping_recovers_scalar_and_residual(self) -> None:
        incoming = np.array([-4.0, 0.4])
        outgoing = 0.75 * incoming
        retention, angle, residual = _horizontal_mapping(incoming, outgoing)
        self.assertAlmostEqual(retention, 0.75)
        self.assertAlmostEqual(angle, 0.0)
        self.assertAlmostEqual(residual, 0.0)

        rotated = outgoing + np.array([0.04, 0.40])
        _, rotated_angle, rotated_residual = _horizontal_mapping(incoming, rotated)
        self.assertGreater(rotated_angle, 5.0)
        self.assertGreater(rotated_residual, 0.35)

    def test_robust_quadratic_limits_one_position_outlier(self) -> None:
        times = np.linspace(-0.16, -0.02, 9)
        truth = 0.20 - 3.0 * times + 0.15 * times * times
        observed = truth.copy()
        observed[4] += 0.08
        coefficients, _ = _robust_quadratic(times, observed)
        self.assertAlmostEqual(float(coefficients[1]), -3.0, delta=0.12)


if __name__ == "__main__":
    unittest.main()
