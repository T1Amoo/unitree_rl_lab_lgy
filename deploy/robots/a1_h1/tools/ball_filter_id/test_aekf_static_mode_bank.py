#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from aekf_static_mode_bank import (
    DEFAULT_MODE_CH,
    DEFAULT_MODE_PRIOR,
    ModeProjection,
    StaticModeBankConfig,
    StaticTableBounceModeBank,
    apply_probability_floor,
    fuse_mode_projections,
    moment_match_gaussians,
    stable_logsumexp,
    tempered_bayesian_weight_update,
)


class StaticModeBankTest(unittest.TestCase):
    def test_frozen_contract_defaults(self) -> None:
        bank = StaticTableBounceModeBank()
        np.testing.assert_allclose(bank.mode_ch, [0.60, 0.65, 0.70])
        np.testing.assert_allclose(bank.weights, [0.25, 0.50, 0.25])
        self.assertEqual(bank.config.eta, 0.25)
        self.assertEqual(bank.config.mahalanobis_clip, 16.0)
        self.assertEqual(bank.config.probability_floor, 0.02)
        self.assertEqual(bank.config.bounce_velocity_std, 0.0)

        exposed = bank.mode_ch
        exposed[0] = 9.0
        np.testing.assert_allclose(bank.mode_ch, DEFAULT_MODE_CH)

    def test_contract_rejects_mode_or_noise_drift(self) -> None:
        with self.assertRaisesRegex(ValueError, "Ch="):
            StaticModeBankConfig(mode_ch=np.array([0.55, 0.65, 0.75]))
        with self.assertRaisesRegex(ValueError, "eta=0.25"):
            StaticModeBankConfig(eta=0.50)
        with self.assertRaisesRegex(ValueError, "bounce_velocity_std=0"):
            StaticModeBankConfig(bounce_velocity_std=0.01)

    def test_accept_before_table_event_does_not_update(self) -> None:
        bank = StaticTableBounceModeBank()
        result = bank.update_weights(
            accepted_by_shared_gate=True,
            mahalanobis=[0.0, 8.0, 16.0],
            table_event_by_mode=[False, False, False],
        )
        np.testing.assert_allclose(result, DEFAULT_MODE_PRIOR)

    def test_reject_latches_event_but_does_not_update(self) -> None:
        bank = StaticTableBounceModeBank()
        rejected = bank.update_weights(
            accepted_by_shared_gate=False,
            mahalanobis=[0.0, 8.0, 16.0],
            table_event_by_mode=[False, True, False],
        )
        np.testing.assert_allclose(rejected, DEFAULT_MODE_PRIOR)
        self.assertTrue(bank.table_event_seen[1])

        accepted = bank.update_weights(
            accepted_by_shared_gate=True,
            mahalanobis=[0.0, 8.0, 16.0],
        )
        self.assertGreater(accepted[0], DEFAULT_MODE_PRIOR[0])
        self.assertLess(accepted[2], DEFAULT_MODE_PRIOR[2])

    def test_reacquire_and_reset_restore_prior_and_clear_event(self) -> None:
        bank = StaticTableBounceModeBank()
        bank.update_weights(
            accepted_by_shared_gate=True,
            mahalanobis=[16.0, 16.0, 0.0],
            table_event_by_mode=[True, False, False],
        )
        self.assertFalse(np.allclose(bank.weights, DEFAULT_MODE_PRIOR))
        bank.reacquire()
        np.testing.assert_allclose(bank.weights, DEFAULT_MODE_PRIOR)
        self.assertFalse(np.any(bank.table_event_seen))

    def test_tempering_mahalanobis_clip_and_logdet(self) -> None:
        clipped = tempered_bayesian_weight_update(
            DEFAULT_MODE_PRIOR, [1.0e9, 0.0, 1.0e9], [0.0, 2.0, 0.0]
        )
        at_limit = tempered_bayesian_weight_update(
            DEFAULT_MODE_PRIOR, [16.0, 0.0, 16.0], [0.0, 2.0, 0.0]
        )
        np.testing.assert_allclose(clipped, at_limit)
        self.assertAlmostEqual(float(clipped.sum()), 1.0)
        self.assertGreaterEqual(float(clipped.min()), 0.02)

    def test_probability_floor_preserves_mass_and_lower_bound(self) -> None:
        result = apply_probability_floor([1.0e-12, 0.90, 0.10], floor=0.02)
        self.assertAlmostEqual(result[0], 0.02)
        self.assertAlmostEqual(float(result.sum()), 1.0)
        self.assertGreaterEqual(float(result.min()), 0.02)
        self.assertAlmostEqual(result[1] / result[2], 9.0)

    def test_stable_logsumexp_handles_extreme_values(self) -> None:
        value = stable_logsumexp([1000.0, 1000.0])
        self.assertAlmostEqual(value, 1000.0 + np.log(2.0))

    def test_moment_matching_includes_between_mode_variance(self) -> None:
        mean, covariance = moment_match_gaussians(
            [0.25, 0.50, 0.25],
            [np.array([0.0]), np.array([1.0]), np.array([2.0])],
            [np.array([[0.1]]), np.array([[0.1]]), np.array([[0.1]])],
        )
        np.testing.assert_allclose(mean, [1.0])
        np.testing.assert_allclose(covariance, [[0.6]])

    @staticmethod
    def _projection(value: float, time_s: float) -> ModeProjection:
        return ModeProjection(
            state=np.array([value, value + 1.0]),
            covariance=np.eye(2) * 0.1,
            time_s=time_s,
        )

    def test_any_positive_weight_projection_failure_is_unavailable(self) -> None:
        result = fuse_mode_projections(
            [0.25, 0.50, 0.25],
            [self._projection(0.0, 0.1), None, self._projection(2.0, 0.3)],
        )
        self.assertFalse(result.available)
        self.assertEqual(result.reason, "mode_1_projection_unavailable")

    def test_projection_fuses_before_clamping(self) -> None:
        result = fuse_mode_projections(
            [0.25, 0.50, 0.25],
            [
                self._projection(0.0, 0.1),
                self._projection(1.0, 0.2),
                self._projection(4.0, 0.3),
            ],
            clamp_low=[-10.0, -10.0],
            clamp_high=[1.25, 2.25],
        )
        self.assertTrue(result.available)
        np.testing.assert_allclose(result.state, [1.25, 2.25])
        self.assertAlmostEqual(result.time_s, 0.2)
        # Unclamped mixture mean is 1.5; covariance must retain that mixture.
        np.testing.assert_allclose(result.covariance, np.eye(2) * 0.1 + 2.25)

    def test_project_and_fuse_invokes_every_mode(self) -> None:
        bank = StaticTableBounceModeBank(StaticModeBankConfig())
        calls: list[int] = []

        def make(index: int):
            def project() -> ModeProjection:
                calls.append(index)
                return self._projection(float(index), 0.1 * index)

            return project

        result = bank.project_and_fuse([make(0), make(1), make(2)])
        self.assertTrue(result.available)
        self.assertEqual(calls, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
