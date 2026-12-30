#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import pandas as pd

from aekf_static_mode_bank import DEFAULT_MODE_PRIOR, StaticTableBounceModeBank
from fit_aekf_shadow import FilterParams, Physics, propagate
from screen_aekf_static_mode_bank import (
    ADAPTIVE_ETA025,
    _atomic_artifact_dir,
    _bank_prediction_at_gate,
    _state_row,
    run_track_mode_bank,
)


class StaticModeBankScreenTest(unittest.TestCase):
    @staticmethod
    def _ballistic_group() -> pd.DataFrame:
        physics = Physics(bounce_ch=0.65)
        state = np.array([0.40, 0.04, 0.84, -3.0, 0.10, -0.80], dtype=float)
        rows = []
        source = 1000.0
        for index in range(28):
            rows.append(
                {
                    "source_s": source,
                    "recv_s": source + 0.050,
                    "x": state[0],
                    "y": state[1],
                    "z": state[2],
                }
            )
            state, _, _ = propagate(state, 0.020, physics)
            source += 0.020
        return pd.DataFrame(rows)

    def test_parallel_replay_uses_one_shared_gate_and_adapts_after_bounce(self) -> None:
        group = self._ballistic_group()
        truth_t = float(group.source_s.max() + 0.05)
        params = FilterParams(bounce_velocity_std=0.0)
        fixed = run_track_mode_bank(
            group, truth_t, params, Physics(), adaptive=False
        )
        adaptive = run_track_mode_bank(
            group, truth_t, params, Physics(), adaptive=True
        )
        self.assertFalse(fixed.empty)
        self.assertFalse(adaptive.empty)
        np.testing.assert_allclose(
            fixed[["mode_weight_0", "mode_weight_1", "mode_weight_2"]],
            np.tile(DEFAULT_MODE_PRIOR, (len(fixed), 1)),
        )
        self.assertTrue(adaptive.mode_event_any_seen.gt(0.5).any())
        final_weights = adaptive.iloc[-1][
            ["mode_weight_0", "mode_weight_1", "mode_weight_2"]
        ].to_numpy(float)
        self.assertAlmostEqual(float(final_weights.sum()), 1.0)
        self.assertGreaterEqual(float(final_weights.min()), 0.02)
        self.assertFalse(np.allclose(final_weights, DEFAULT_MODE_PRIOR))
        self.assertEqual(int(np.argmax(final_weights)), 1)
        # eta=0 and eta=.25 are exactly equivalent before the first mode bounce.
        pre_event = adaptive.mode_event_any_seen.lt(0.5)
        self.assertTrue(pre_event.any())
        for mode in range(3):
            for axis in range(6):
                np.testing.assert_allclose(
                    adaptive.loc[pre_event, f"m{mode}_s{axis}"],
                    fixed.loc[pre_event, f"m{mode}_s{axis}"],
                )
        # Acceptance/reacquisition is one scalar decision shared by all modes;
        # there are deliberately no per-mode accepted columns.
        self.assertIn("accepted", adaptive)
        self.assertFalse(any(column.endswith("_accepted") for column in adaptive))

    def test_shared_reject_coasts_all_modes_and_reacquire_restores_prior(self) -> None:
        group = self._ballistic_group()
        # A coherent offset track triggers five shared rejects, then one shared
        # reacquisition.  It is synthetic and exercises synchronization only.
        group.loc[group.index >= 14, "y"] += 0.20
        replay = run_track_mode_bank(
            group,
            float(group.source_s.max() + 0.05),
            FilterParams(bounce_velocity_std=0.0),
            Physics(),
            adaptive=True,
        )
        rejected_indices = replay.index[replay.accepted.lt(0.5)]
        self.assertGreaterEqual(len(rejected_indices), 1)
        rejected_index = int(rejected_indices[0])
        before = replay.loc[rejected_index - 1]
        rejected = replay.loc[rejected_index]
        dt = float(rejected.source_s - before.source_s)
        for mode, ch in enumerate((0.60, 0.65, 0.70)):
            previous_state = before[
                [f"m{mode}_s{axis}" for axis in range(6)]
            ].to_numpy(float)
            expected, _, _ = propagate(
                previous_state, dt, Physics(bounce_ch=ch)
            )
            actual = rejected[
                [f"m{mode}_s{axis}" for axis in range(6)]
            ].to_numpy(float)
            np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(
            rejected[["mode_weight_0", "mode_weight_1", "mode_weight_2"]].to_numpy(float),
            before[["mode_weight_0", "mode_weight_1", "mode_weight_2"]].to_numpy(float),
        )

        reacquired = replay[replay.reacquired.gt(0.5)]
        self.assertEqual(len(reacquired), 1)
        np.testing.assert_allclose(
            reacquired.iloc[0][
                ["mode_weight_0", "mode_weight_1", "mode_weight_2"]
            ].to_numpy(float),
            DEFAULT_MODE_PRIOR,
        )
        self.assertEqual(float(reacquired.iloc[0].mode_event_any_seen), 0.0)

    def test_actor_tick_projects_each_mode_before_fusion(self) -> None:
        bank = StaticTableBounceModeBank()
        states = [
            np.array([0.0, 0.00, 1.10, -3.0, 0.0, -0.2]),
            np.array([0.0, 0.05, 1.10, -3.0, 0.0, -0.2]),
            np.array([0.0, 0.10, 1.10, -3.0, 0.0, -0.2]),
        ]
        covariances = [np.eye(6) * 0.01 for _ in states]
        row = _state_row(
            source_s=10.0,
            recv_s=10.05,
            last_accepted_source_s=10.0,
            last_accepted_recv_s=10.05,
            accepted=True,
            reacquired=False,
            innovation_norm=0.0,
            mahalanobis=[0.0, 0.0, 0.0],
            innovation_logdet=[0.0, 0.0, 0.0],
            model_bounced=[False, False, False],
            states=states,
            covariances=covariances,
            bank=bank,
            consecutive_rejections=0,
            filter_context="accepted",
        )
        prediction = _bank_prediction_at_gate(
            pd.DataFrame([row]),
            pd.Series({"decision_time_s": 10.06}),
            SimpleNamespace(actor_y_range=(-0.2, 0.2), actor_z_range=(0.8, 1.4)),
            ADAPTIVE_ETA025,
            Physics(),
        )
        self.assertEqual(prediction["failure_reason"], "valid")
        self.assertAlmostEqual(prediction["mode_weight_0"], 0.25)
        self.assertAlmostEqual(prediction["mode_weight_1"], 0.50)
        self.assertAlmostEqual(prediction["mode_weight_2"], 0.25)
        self.assertGreaterEqual(prediction["pred_y"], 0.0)
        self.assertLessEqual(prediction["pred_y"], 0.10)

    def test_artifact_directory_appears_only_after_writer_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "artifact"

            def writer(temporary: Path) -> None:
                self.assertFalse(target.exists())
                (temporary / "manifest.json").write_text("{}\n", encoding="utf-8")

            _atomic_artifact_dir(target, writer)
            self.assertTrue((target / "manifest.json").is_file())
            with self.assertRaises(FileExistsError):
                _atomic_artifact_dir(target, writer)


if __name__ == "__main__":
    unittest.main()
