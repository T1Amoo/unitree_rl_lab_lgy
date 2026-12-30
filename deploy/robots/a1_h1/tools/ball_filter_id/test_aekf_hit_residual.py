from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aekf_hit_residual import (
    ResidualBounds,
    TinyMLPResidual,
    WeightedRidgeResidual,
    WeightedStandardizer,
    apply_bounded_residual,
    assert_causal_feature_contract,
    ball_equal_sample_weights,
    horizon_priority_weight,
)


def test_horizon_weights_keep_last_100ms_for_admission_only() -> None:
    weight = horizon_priority_weight(np.asarray([0.075, 0.15, 0.25, 0.35, 0.45]))
    np.testing.assert_allclose(weight, [0.0, 1.0, 0.6, 0.25, 0.0])


def test_ball_weights_are_equal_despite_different_tick_counts() -> None:
    frame = pd.DataFrame(
        {
            "ball_id": ["short", "long", "long", "long"],
            "true_horizon_s": [0.15, 0.15, 0.25, 0.35],
        }
    )
    weight = ball_equal_sample_weights(frame)
    np.testing.assert_allclose(weight[0], 1.0)
    np.testing.assert_allclose(weight[1:].sum(), 1.0)


def test_causal_contract_fails_closed_on_truth_feature() -> None:
    assert_causal_feature_contract(["base_horizon_s", "tick_state_vx"])
    with pytest.raises(ValueError, match="non-causal"):
        assert_causal_feature_contract(["tick_state_vx", "true_horizon_s"])


def test_weighted_standardizer_imputes_with_train_mean() -> None:
    values = np.asarray([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
    scaler = WeightedStandardizer.fit(values, np.ones(3))
    transformed = scaler.transform(np.asarray([[np.nan, np.nan]]))
    np.testing.assert_allclose(transformed, np.zeros((1, 2)), atol=1.0e-12)


def test_ridge_recovers_small_bounded_linear_residual() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, 3))
    target = np.column_stack((0.02 * x[:, 0], -0.03 * x[:, 1], 0.01 * x[:, 2]))
    model = WeightedRidgeResidual.fit(
        x, target, np.ones(len(x)), bounds=ResidualBounds(), alpha=1.0e-6
    )
    prediction = model.predict(x)
    assert float(np.mean(np.abs(prediction - target))) < 2.0e-5


def test_tiny_mlp_is_deterministic_and_improves_over_zero() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(160, 4))
    target = np.column_stack(
        (0.04 * np.tanh(x[:, 0]), 0.05 * np.tanh(x[:, 1]), 0.02 * np.tanh(x[:, 2]))
    )
    kwargs = dict(
        bounds=ResidualBounds(), seed=19, hidden=8, epochs=250,
        learning_rate=3.0e-3, l2=1.0e-4,
    )
    first = TinyMLPResidual.fit(x, target, np.ones(len(x)), **kwargs)
    second = TinyMLPResidual.fit(x, target, np.ones(len(x)), **kwargs)
    prediction = first.predict(x)
    np.testing.assert_allclose(prediction, second.predict(x), atol=1.0e-12)
    assert float(np.mean(np.abs(prediction - target))) < 0.5 * float(np.mean(np.abs(target)))


def test_apply_residual_enforces_output_and_actor_bounds() -> None:
    frame = pd.DataFrame(
        {
            "base_pred_y": [0.0], "base_pred_z": [1.0], "base_horizon_s": [0.15],
            "decision_t": [10.0], "actor_y_min": [-0.05], "actor_y_max": [0.05],
            "actor_z_min": [0.9], "actor_z_max": [1.1],
        }
    )
    corrected = apply_bounded_residual(
        frame, np.asarray([[2.0, -2.0, 2.0]]), ResidualBounds()
    )
    np.testing.assert_allclose(corrected[["pred_y", "pred_z"]], [[0.05, 0.9]])
    np.testing.assert_allclose(corrected.pred_t, [10.25])
    np.testing.assert_allclose(
        corrected[["delta_y", "delta_z", "delta_t"]], [[0.12, -0.18, 0.10]]
    )
