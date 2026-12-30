#!/usr/bin/env python3

from __future__ import annotations

import math
import unittest

import pandas as pd

from screen_aekf_continuous_admission import (
    assert_equal_denominators,
    continuous_epoch_ids,
    delayed_output_states,
    summarize_admission,
)


class ContinuousAdmissionTest(unittest.TestCase):
    def test_epoch_ignores_jump_and_nonpositive_source_dt(self) -> None:
        camera = pd.DataFrame(
            {
                "source_s": [0.00, 0.02, 0.01, 0.03],
                "recv_s": [0.00, 0.02, 0.04, 0.06],
                # The 1 m jump is deliberately irrelevant to the epoch rule.
                "x": [0.0, 1.0, 1.0, 1.0],
            }
        )
        epochs = continuous_epoch_ids(camera, max_gap_s=0.25)
        self.assertEqual(epochs.tolist(), [1, 1, 1, 1])

    def test_positive_source_and_receive_stale_gaps_each_reset(self) -> None:
        camera = pd.DataFrame(
            {
                # Row 2 resets by receive gap only.  Row 3 resets independently
                # by a positive source gap.  Row 4 is out-of-order and stays.
                "source_s": [0.00, 0.02, 0.03, 0.40, 0.39],
                "recv_s": [0.00, 0.02, 0.40, 0.42, 0.44],
            }
        )
        epochs = continuous_epoch_ids(camera, max_gap_s=0.25)
        self.assertEqual(epochs.tolist(), [1, 1, 2, 3, 3])

    def test_output_delay_changes_availability_not_source_clock(self) -> None:
        states = pd.DataFrame(
            {
                "source_s": [1.00, 1.02],
                "recv_s": [1.05, 1.07],
                "last_accepted_source_s": [1.00, 1.02],
                "last_accepted_recv_s": [1.05, 1.07],
            }
        )
        shifted = delayed_output_states(states, 0.005)
        self.assertEqual(shifted.source_s.tolist(), states.source_s.tolist())
        self.assertEqual(
            shifted.last_accepted_source_s.tolist(),
            states.last_accepted_source_s.tolist(),
        )
        self.assertAlmostEqual(float(shifted.recv_s.iloc[0]), 1.055)
        self.assertAlmostEqual(float(shifted.last_accepted_recv_s.iloc[1]), 1.075)

    def test_equal_denominator_rejects_missing_method_tick(self) -> None:
        ledger = pd.DataFrame(
            [
                {"trace": "a", "track": 1, "gate_seq": 1, "method": "baseline"},
                {"trace": "a", "track": 1, "gate_seq": 1, "method": "aekf"},
                {"trace": "a", "track": 1, "gate_seq": 2, "method": "baseline"},
            ]
        )
        with self.assertRaisesRegex(ValueError, "unequal decision denominator"):
            assert_equal_denominators(ledger)

    def test_first_actor_and_first_current_ball_have_distinct_semantics(self) -> None:
        rows = []
        for method in ("current_alpha_beta_mlp", "aekf_cont_delay0ms"):
            for index, decision_t in enumerate((10.00, 10.04, 10.08)):
                is_aekf = method.startswith("aekf")
                rows.append(
                    {
                        "trace": "synthetic.csv",
                        "split": "posthoc",
                        "track": 7,
                        "gate_seq": index,
                        "method": method,
                        "decision_t": decision_t,
                        "clean_track_recv_start_t": 10.00,
                        "in_metric_window": 1.0,
                        "jump_only_continuation": 1.0,
                        "available_yz": True,
                        "available_t": True,
                        # The first two finite AEKF outputs are explicitly an
                        # old-ball coast; only the third accepted posterior is
                        # attributable to this camera track.
                        "current_ball_available_yz": bool(is_aekf and index == 2),
                        "error_y": 0.01,
                        "error_z": -0.01,
                        "error_t": 0.01,
                        "false_accept_yz": False,
                        "false_accept_t": False,
                    }
                )
        report = summarize_admission(pd.DataFrame(rows))
        methods = report["splits"]["posthoc"]["methods"]
        aekf = methods["aekf_cont_delay0ms"]
        baseline = methods["current_alpha_beta_mlp"]
        self.assertAlmostEqual(
            aekf["first_actor_available_yz"]["latency_ms_median"], 0.0
        )
        self.assertAlmostEqual(
            aekf["first_current_ball_available_yz"]["latency_ms_median"], 80.0
        )
        self.assertTrue(
            baseline["first_current_ball_available_yz"][
                "not_observable_for_recorded_baseline"
            ]
        )
        self.assertEqual(
            aekf["first_actor_available_yz"]["events"],
            aekf["first_current_ball_available_yz"]["events"],
        )
        self.assertTrue(math.isfinite(aekf["metric_errors"]["t_p95"]))


if __name__ == "__main__":
    unittest.main()
