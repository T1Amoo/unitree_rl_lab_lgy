#!/usr/bin/env python3

from __future__ import annotations

import math
import unittest

import pandas as pd

from aekf_diagnostics import summarize_decision_diagnostics


def _row(
    *,
    track: int,
    gate: int,
    method: str,
    decision_t: float,
    available: bool,
    pred_y: float = math.nan,
    pred_z: float = math.nan,
    bounce_t: float = math.nan,
    reason: str = "valid",
) -> dict[str, object]:
    return {
        "trace": "synthetic.csv",
        "split": "test",
        "track": track,
        "gate_seq": gate,
        "method": method,
        "decision_t": decision_t,
        "truth_t": 1.0,
        "truth_y": 0.0,
        "truth_z": 1.0,
        "pred_y": pred_y,
        "pred_z": pred_z,
        "pred_t": 1.0 if available else math.nan,
        "raw_pred_y": pred_y,
        "raw_pred_z": pred_z,
        "failure_reason": reason,
        "failure_reason_t": reason,
        "bounce_detect_t": bounce_t,
    }


class DiagnosticMetricsTest(unittest.TestCase):
    def _ledger(self) -> pd.DataFrame:
        rows = []
        values = {
            "A": [
                (False, math.nan, math.nan),
                (True, 0.00, 1.00),
                (True, 0.01, 1.02),
                (True, 0.04, 1.06),
                (True, 0.07, 1.08),
            ],
            "B": [
                (False, math.nan, math.nan),
                (False, math.nan, math.nan),
                (True, 0.02, 1.01),
                (True, 0.08, 1.09),
                (True, 0.10, 1.10),
            ],
        }
        decisions = [0.00, 0.02, 0.04, 0.08, 0.12]
        for method, samples in values.items():
            for gate, (decision_t, sample) in enumerate(zip(decisions, samples), start=1):
                available, pred_y, pred_z = sample
                rows.append(
                    _row(
                        track=1,
                        gate=gate,
                        method=method,
                        decision_t=decision_t,
                        available=available,
                        pred_y=pred_y,
                        pred_z=pred_z,
                        bounce_t=0.01,
                        reason="valid" if available else "not_initialized",
                    )
                )
        for method in ("A", "B"):
            for gate, decision_t in ((20, 0.20), (21, 0.24)):
                rows.append(
                    _row(
                        track=2,
                        gate=gate,
                        method=method,
                        decision_t=decision_t,
                        available=False,
                        reason="no_crossing_within_horizon",
                    )
                )
        return pd.DataFrame(rows)

    def test_latency_censoring_and_paired_jump(self) -> None:
        report = summarize_decision_diagnostics(self._ledger())
        methods = report["splits"]["test"]["methods"]
        self.assertEqual(methods["A"]["first_available_yz"]["events"], 2)
        self.assertEqual(methods["A"]["first_available_yz"]["censored"], 1)
        self.assertAlmostEqual(
            methods["A"]["bounce_reacquire_yz_100ms"]["latency_ms_median"],
            10.0,
        )
        self.assertAlmostEqual(
            methods["B"]["bounce_reacquire_yz_100ms"]["latency_ms_median"],
            30.0,
        )
        self.assertEqual(methods["A"]["jump_yz_m_n"], 1)
        self.assertAlmostEqual(methods["A"]["jump_yz_m_p95"], 0.05)
        self.assertAlmostEqual(methods["B"]["jump_yz_m_p95"], 0.10)

    def test_duplicate_decision_method_is_rejected(self) -> None:
        ledger = self._ledger()
        duplicate = pd.concat([ledger, ledger.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "row key is not unique"):
            summarize_decision_diagnostics(duplicate)

    def test_first_available_excludes_left_truncated_track(self) -> None:
        ledger = self._ledger()
        ledger["track_recv_start_t"] = ledger.track.map({1: -0.20, 2: 0.20})
        ledger["track_window_start_t"] = ledger.track.map({1: 0.00, 2: 0.20})
        report = summarize_decision_diagnostics(ledger)
        metric = report["splits"]["test"]["methods"]["A"]["first_available_yz"]
        self.assertEqual(metric["total_tracks"], 2)
        self.assertEqual(metric["left_truncated"], 1)
        self.assertEqual(metric["events"], 1)
        self.assertEqual(metric["censored"], 1)


if __name__ == "__main__":
    unittest.main()
