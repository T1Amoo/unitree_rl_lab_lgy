#!/usr/bin/env python3

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from audit_distance_dependent_r import (
    AuditConfig,
    DEFAULT_DETRENDERS,
    DetrenderSpec,
    assess_identifiability,
    fit_proxy_curves,
    interpolate_sigma,
    loo_polynomial_residuals,
    pava_non_decreasing,
)


class DistanceDependentRTest(unittest.TestCase):
    def test_weighted_pava_is_monotone_and_pools_violations(self) -> None:
        result = pava_non_decreasing([1.0, 4.0, 2.0, 5.0], [1.0, 1.0, 2.0, 1.0])
        np.testing.assert_allclose(result, [1.0, 8.0 / 3.0, 8.0 / 3.0, 5.0])
        self.assertTrue(np.all(np.diff(result) >= 0.0))

    @staticmethod
    def _synthetic_camera(seed: int = 7) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rows = []
        camera = np.array([-1.65, 0.07, 0.76])
        for session_index in range(3):
            for track in range(16):
                t = np.arange(27, dtype=float) / 60.0
                # Incoming, smooth cubic path; no table event in this window.
                clean = np.column_stack(
                    (
                        1.20 - (4.0 + 0.05 * track) * t,
                        0.04 + 0.25 * t + 0.03 * t**2,
                        1.15 + 0.8 * t - 4.905 * t**2 + 0.08 * t**3,
                    )
                )
                distance = np.linalg.norm(clean - camera, axis=1)
                sigma = np.column_stack(
                    (
                        0.002 + 0.003 * distance,
                        0.0015 + 0.0010 * distance,
                        0.0025 + 0.0020 * distance,
                    )
                )
                noisy = clean + rng.normal(size=clean.shape) * sigma
                for index in range(len(t)):
                    rows.append(
                        {
                            "trace": f"trace{session_index}",
                            "session": f"session{session_index}",
                            "split": "train",
                            "track": 100 * session_index + track,
                            "seq": index + 1,
                            "source_s": 1000.0 + 10.0 * track + t[index],
                            "recv_s": 1000.05 + 10.0 * track + t[index],
                            "x": noisy[index, 0],
                            "y": noisy[index, 1],
                            "z": noisy[index, 2],
                            "distance_m": distance[index],
                            "camera_depth_x_m": clean[index, 0] - camera[0],
                            "pose_source": "logged_camera_pose_world",
                            "hit_plane_x": -1.40,
                        }
                    )
        return pd.DataFrame(rows)

    def test_local_proxy_and_monotone_anisotropic_curve_recover_trend(self) -> None:
        config = AuditConfig(
            min_train_rows=200,
            min_rows_per_bin=15,
            bins=5,
            bounce_guard_s=0.0,
        )
        residuals = loo_polynomial_residuals(
            self._synthetic_camera(), DetrenderSpec("quadratic_w4", 2, 4), config
        )
        self.assertGreater(len(residuals), 200)
        curves, _, _ = fit_proxy_curves(residuals, "quadratic_w4", config)
        grid = np.array([1.0, 2.5])
        for axis in ("x", "y", "z"):
            sigma = interpolate_sigma(curves, axis, grid)
            self.assertGreaterEqual(sigma[1], sigma[0])
        x_sigma = interpolate_sigma(curves, "x", grid)
        y_sigma = interpolate_sigma(curves, "y", grid)
        self.assertGreater(x_sigma[1] / x_sigma[0], y_sigma[1] / y_sigma[0])

    def test_formal_admission_is_no_go_without_independent_truth(self) -> None:
        config = AuditConfig(min_train_rows=1, min_validation_rows=1)
        residual_rows = []
        for spec in DEFAULT_DETRENDERS:
            for split, sessions in (("train", ("a", "b", "c")), ("validation", ("d", "e"))):
                for session in sessions:
                    for index in range(6):
                        residual_rows.append(
                            {
                                "detrender": spec.name,
                                "split": split,
                                "session": session,
                                "track": index,
                                "distance_m": 0.5 + index * 0.2,
                            }
                        )
        residuals = pd.DataFrame(residual_rows)
        curve_rows = []
        for spec in DEFAULT_DETRENDERS:
            for axis in ("x", "y", "z"):
                for distance, variance in ((0.5, 1.0e-5), (1.5, 2.0e-5)):
                    curve_rows.append(
                        {
                            "detrender": spec.name,
                            "axis": axis,
                            "distance_m": distance,
                            "fitted_variance_m2": variance,
                        }
                    )
        curves = pd.DataFrame(curve_rows)
        evaluation = pd.DataFrame(
            [
                {
                    "split": "validation",
                    "detrender": DEFAULT_DETRENDERS[0].name,
                    "axis": axis,
                    "curve_to_constant_delta_nll": -0.05,
                }
                for axis in ("x", "y", "z")
            ]
        )
        metadata = [
            {"split": "train", "pose_source": "logged_camera_pose_world"}
            for _ in range(3)
        ]
        result = assess_identifiability(
            residuals,
            {
                spec.name: curves[curves.detrender.eq(spec.name)].reset_index(drop=True)
                for spec in DEFAULT_DETRENDERS
            },
            evaluation,
            metadata,
            config,
        )
        self.assertFalse(result["measurement_r_deployment_go"])
        self.assertEqual(result["formal_decision"], "NO-GO")
        self.assertFalse(result["gates"]["independent_position_reference_present"])
        self.assertIn("single dynamic stereo stream", result["reasons"][0])


if __name__ == "__main__":
    unittest.main()
