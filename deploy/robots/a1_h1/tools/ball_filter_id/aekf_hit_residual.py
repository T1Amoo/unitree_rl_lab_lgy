#!/usr/bin/env python3
"""Pure-offline bounded residual models for AEKF hit-plane predictions.

This module deliberately contains no ROS, camera, robot, FSM, or cloud code.
The residual model consumes only values that exist at an actor decision tick;
future hit-plane truth is used only to form offline supervision targets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResidualBounds:
    """Hard output bounds in actor hit-plane units."""

    delta_y_m: float = 0.12
    delta_z_m: float = 0.18
    delta_t_s: float = 0.10

    def array(self) -> np.ndarray:
        value = np.asarray(
            [self.delta_y_m, self.delta_z_m, self.delta_t_s], dtype=np.float64
        )
        if not np.isfinite(value).all() or np.any(value <= 0.0):
            raise ValueError(f"residual bounds must be finite and positive: {asdict(self)}")
        return value


@dataclass(frozen=True)
class HorizonWeighting:
    """Predeclared loss emphasis; horizon is offline truth, never an input."""

    # The last 50--100 ms is an admission/stability window, not a fitting
    # window: at that point the arm should already be settling instead of
    # accepting a newly learned large correction.
    near_50_100: float = 0.00
    primary_100_200: float = 1.00
    support_200_300: float = 0.60
    far_300_400: float = 0.25


TARGET_COLUMNS = ("target_delta_y", "target_delta_z", "target_delta_t")


def horizon_priority_weight(
    horizon_s: np.ndarray | pd.Series | float,
    weighting: HorizonWeighting = HorizonWeighting(),
) -> np.ndarray:
    """Return the fixed 50--400 ms piecewise supervision weight."""

    horizon = np.asarray(horizon_s, dtype=np.float64)
    output = np.zeros_like(horizon, dtype=np.float64)
    output[(horizon >= 0.05) & (horizon < 0.10)] = weighting.near_50_100
    output[(horizon >= 0.10) & (horizon < 0.20)] = weighting.primary_100_200
    output[(horizon >= 0.20) & (horizon < 0.30)] = weighting.support_200_300
    output[(horizon >= 0.30) & (horizon <= 0.40)] = weighting.far_300_400
    return output


def ball_equal_sample_weights(
    frame: pd.DataFrame,
    *,
    ball_column: str = "ball_id",
    horizon_column: str = "true_horizon_s",
    weighting: HorizonWeighting = HorizonWeighting(),
) -> np.ndarray:
    """Give every ball equal total weight, then emphasize its useful ticks.

    A long or high-frame-rate trajectory therefore cannot dominate a short
    trajectory.  Each nonempty ball sums to one before the global normalization
    used by a learner.
    """

    if ball_column not in frame or horizon_column not in frame:
        raise ValueError(f"missing {ball_column!r} or {horizon_column!r}")
    raw = horizon_priority_weight(frame[horizon_column].to_numpy(float), weighting)
    output = np.zeros(len(frame), dtype=np.float64)
    balls = frame[ball_column].astype(str).to_numpy()
    for ball in pd.unique(balls):
        mask = balls == ball
        total = float(raw[mask].sum())
        if total > 0.0:
            output[mask] = raw[mask] / total
    return output


@dataclass
class WeightedStandardizer:
    """Train-only weighted feature normalization with causal NaN imputation."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, sample_weight: np.ndarray) -> "WeightedStandardizer":
        values = np.asarray(values, dtype=np.float64)
        weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if values.ndim != 2 or len(values) != len(weight):
            raise ValueError("feature/weight shape mismatch")
        if not np.isfinite(weight).all() or np.any(weight < 0.0) or weight.sum() <= 0.0:
            raise ValueError("sample weights must be finite, non-negative, and nonempty")
        finite = np.isfinite(values)
        weighted = np.where(finite, weight[:, None], 0.0)
        denominator = weighted.sum(axis=0)
        if np.any(denominator <= 0.0):
            missing = np.flatnonzero(denominator <= 0.0).tolist()
            raise ValueError(f"train features are entirely missing at columns {missing}")
        safe = np.where(finite, values, 0.0)
        mean = (weighted * safe).sum(axis=0) / denominator
        variance = (weighted * np.where(finite, (values - mean) ** 2, 0.0)).sum(
            axis=0
        ) / denominator
        scale = np.sqrt(np.maximum(variance, 1.0e-12))
        scale[scale < 1.0e-6] = 1.0
        return cls(mean=mean, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean):
            raise ValueError("feature shape does not match fitted standardizer")
        imputed = np.where(np.isfinite(values), values, self.mean)
        return (imputed - self.mean) / self.scale


@dataclass
class WeightedRidgeResidual:
    coefficient: np.ndarray
    intercept: np.ndarray
    bounds: ResidualBounds
    alpha: float

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray,
        *,
        bounds: ResidualBounds,
        alpha: float,
    ) -> "WeightedRidgeResidual":
        x = np.asarray(x, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or target.shape != (len(x), 3) or len(weight) != len(x):
            raise ValueError("ridge input shape mismatch")
        if alpha < 0.0 or not math.isfinite(alpha):
            raise ValueError("alpha must be finite and non-negative")
        if weight.sum() <= 0.0:
            raise ValueError("ridge requires positive sample weight")
        limit = bounds.array()
        y = np.clip(target / limit, -1.0, 1.0)
        design = np.column_stack((np.ones(len(x)), x))
        normalized_weight = weight * (len(weight) / weight.sum())
        lhs = design.T @ (normalized_weight[:, None] * design)
        penalty = np.eye(design.shape[1]) * float(alpha)
        penalty[0, 0] = 0.0
        rhs = design.T @ (normalized_weight[:, None] * y)
        try:
            solution = np.linalg.solve(lhs + penalty, rhs)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(lhs + penalty, rhs, rcond=None)[0]
        return cls(
            coefficient=solution[1:],
            intercept=solution[0],
            bounds=bounds,
            alpha=float(alpha),
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        normalized = x @ self.coefficient + self.intercept
        return np.clip(normalized, -1.0, 1.0) * self.bounds.array()


@dataclass
class TinyMLPResidual:
    """A deterministic one-hidden-layer residual network with bounded output."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    bounds: ResidualBounds
    training_loss: list[float]

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray,
        *,
        bounds: ResidualBounds,
        seed: int = 20260811,
        hidden: int = 16,
        epochs: int = 400,
        learning_rate: float = 2.0e-3,
        l2: float = 1.0e-3,
        huber_delta: float = 0.25,
    ) -> "TinyMLPResidual":
        x = np.asarray(x, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or target.shape != (len(x), 3) or len(weight) != len(x):
            raise ValueError("MLP input shape mismatch")
        if hidden <= 0 or epochs <= 0 or learning_rate <= 0.0 or l2 < 0.0:
            raise ValueError("invalid MLP hyperparameters")
        if weight.sum() <= 0.0:
            raise ValueError("MLP requires positive sample weight")
        normalized_target = np.clip(target / bounds.array(), -1.0, 1.0)
        weight = weight / weight.sum()
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0.0, 1.0 / math.sqrt(max(x.shape[1], 1)), (x.shape[1], hidden))
        b1 = np.zeros(hidden, dtype=np.float64)
        # A residual layer must start as the identity path.  The first update
        # learns the output head; gradients reach w1 from the second update.
        w2 = np.zeros((hidden, 3), dtype=np.float64)
        b2 = np.zeros(3, dtype=np.float64)
        parameters = [w1, b1, w2, b2]
        first_moment = [np.zeros_like(value) for value in parameters]
        second_moment = [np.zeros_like(value) for value in parameters]
        beta1, beta2, epsilon = 0.9, 0.999, 1.0e-8
        losses: list[float] = []
        for step in range(1, epochs + 1):
            hidden_value = np.tanh(x @ w1 + b1)
            output = np.tanh(hidden_value @ w2 + b2)
            error = output - normalized_target
            absolute = np.abs(error)
            huber = np.where(
                absolute <= huber_delta,
                0.5 * error**2,
                huber_delta * (absolute - 0.5 * huber_delta),
            )
            losses.append(
                float(np.sum(weight[:, None] * huber) / 3.0)
                + 0.5 * l2 * float(np.sum(w1**2) + np.sum(w2**2))
            )
            derivative = np.where(
                absolute <= huber_delta, error, huber_delta * np.sign(error)
            )
            grad_output = weight[:, None] * derivative / 3.0
            grad_logits = grad_output * (1.0 - output**2)
            grad_w2 = hidden_value.T @ grad_logits + l2 * w2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = (grad_logits @ w2.T) * (1.0 - hidden_value**2)
            grad_w1 = x.T @ grad_hidden + l2 * w1
            grad_b1 = grad_hidden.sum(axis=0)
            gradients = [grad_w1, grad_b1, grad_w2, grad_b2]
            for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
                first_moment[index] = beta1 * first_moment[index] + (1.0 - beta1) * gradient
                second_moment[index] = beta2 * second_moment[index] + (1.0 - beta2) * gradient**2
                m_hat = first_moment[index] / (1.0 - beta1**step)
                v_hat = second_moment[index] / (1.0 - beta2**step)
                parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        return cls(w1=w1, b1=b1, w2=w2, b2=b2, bounds=bounds, training_loss=losses)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        hidden = np.tanh(x @ self.w1 + self.b1)
        return np.tanh(hidden @ self.w2 + self.b2) * self.bounds.array()


def apply_bounded_residual(
    frame: pd.DataFrame,
    delta: np.ndarray,
    bounds: ResidualBounds,
) -> pd.DataFrame:
    """Apply a correction using only base predictions and fixed actor clamps."""

    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (len(frame), 3):
        raise ValueError("residual output shape mismatch")
    bounded = np.clip(delta, -bounds.array(), bounds.array())
    output = frame.copy()
    output["delta_y"] = bounded[:, 0]
    output["delta_z"] = bounded[:, 1]
    output["delta_t"] = bounded[:, 2]
    output["pred_y"] = np.clip(
        output.base_pred_y.to_numpy(float) + bounded[:, 0],
        output.actor_y_min.to_numpy(float),
        output.actor_y_max.to_numpy(float),
    )
    output["pred_z"] = np.clip(
        output.base_pred_z.to_numpy(float) + bounded[:, 1],
        output.actor_z_min.to_numpy(float),
        output.actor_z_max.to_numpy(float),
    )
    corrected_horizon = np.clip(
        output.base_horizon_s.to_numpy(float) + bounded[:, 2], 0.02, 0.60
    )
    output["pred_t"] = output.decision_t.to_numpy(float) + corrected_horizon
    return output


def assert_causal_feature_contract(feature_columns: tuple[str, ...] | list[str]) -> None:
    """Fail closed if a truth/label/future field is ever added as model input."""

    forbidden_tokens = ("truth", "true_", "target", "label", "future", "error")
    bad = [
        name
        for name in feature_columns
        if any(token in str(name).lower() for token in forbidden_tokens)
    ]
    if bad:
        raise ValueError(f"non-causal residual features are forbidden: {bad}")
