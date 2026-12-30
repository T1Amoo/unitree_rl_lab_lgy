#!/usr/bin/env python3
"""Pure offline utilities for a fixed three-mode table-bounce filter bank.

This module deliberately does not propagate or update an EKF.  The caller owns
one complete filter state per fixed horizontal-retention mode and supplies the
per-mode innovation statistics after applying one shared innovation gate.  The
bank only owns the per-ball mode probabilities and the operations required to
turn the three posteriors into one downstream estimate.

The contract is intentionally narrow:

* horizontal-retention modes are fixed at ``[0.60, 0.65, 0.70]``;
* a ball starts (and reacquires) with prior ``[0.25, 0.50, 0.25]``;
* there is no Markov transition or cross-mode state mixing;
* rejected measurements never change mode probabilities;
* accepted measurements update probabilities only after at least one mode has
  experienced its table event during the current ball;
* Gaussian log likelihoods are tempered by ``eta=0.25``, Mahalanobis distance
  is clipped at 16, and every mode retains probability at least 0.02.

It is an offline research primitive, not an online/ROS/C++ implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


DEFAULT_MODE_CH = np.array([0.60, 0.65, 0.70], dtype=np.float64)
DEFAULT_MODE_PRIOR = np.array([0.25, 0.50, 0.25], dtype=np.float64)


def _as_probability_vector(values: Sequence[float], *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a non-empty finite vector")
    if np.any(vector < 0.0):
        raise ValueError(f"{name} must be non-negative")
    total = float(vector.sum())
    if not total > 0.0:
        raise ValueError(f"{name} must have positive mass")
    return vector / total


def stable_logsumexp(values: Sequence[float]) -> float:
    """Return ``log(sum(exp(values)))`` without avoidable overflow."""

    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0 or np.isnan(vector).any():
        raise ValueError("values must be a non-empty vector without NaN")
    maximum = float(np.max(vector))
    if maximum == -math.inf:
        return -math.inf
    if maximum == math.inf:
        return math.inf
    return maximum + math.log(float(np.exp(vector - maximum).sum()))


def normalize_log_weights(log_weights: Sequence[float]) -> np.ndarray:
    """Normalize log weights using :func:`stable_logsumexp`."""

    vector = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    normalizer = stable_logsumexp(vector)
    if not math.isfinite(normalizer):
        raise ValueError("log weights must contain finite normalizable mass")
    result = np.exp(vector - normalizer)
    return result / float(result.sum())


def apply_probability_floor(
    probabilities: Sequence[float], floor: float = 0.02
) -> np.ndarray:
    """Normalize probabilities while enforcing an exact per-mode lower bound.

    Probability already above the floor is left unchanged.  If one or more
    entries violate it, those entries are fixed to ``floor`` and the remaining
    mass is distributed among the other entries in their original ratio.
    """

    result = _as_probability_vector(probabilities, name="probabilities")
    count = int(result.size)
    if not math.isfinite(floor) or floor < 0.0 or floor * count >= 1.0:
        raise ValueError("floor must be finite, non-negative, and floor*n < 1")
    if np.all(result >= floor):
        return result

    fixed = np.zeros(count, dtype=bool)
    while True:
        newly_fixed = (~fixed) & (result < floor)
        if not np.any(newly_fixed):
            break
        fixed |= newly_fixed
        free = ~fixed
        result[fixed] = floor
        remaining = 1.0 - floor * int(fixed.sum())
        if not np.any(free):
            raise ValueError("probability floor leaves no free mode")
        free_mass = float(result[free].sum())
        if free_mass <= 0.0:
            result[free] = remaining / int(free.sum())
        else:
            result[free] *= remaining / free_mass

    # Guard only against round-off; it does not alter the mathematical floor.
    result /= float(result.sum())
    if float(np.min(result)) < floor - 1.0e-12:
        raise RuntimeError("failed to enforce probability floor")
    return result


def tempered_bayesian_weight_update(
    weights: Sequence[float],
    mahalanobis: Sequence[float],
    innovation_logdet: Sequence[float] | None = None,
    *,
    eta: float = 0.25,
    mahalanobis_clip: float = 16.0,
    probability_floor: float = 0.02,
) -> np.ndarray:
    """Apply one stable tempered Gaussian-likelihood weight update.

    ``innovation_logdet`` is ``log(det(S))`` for each mode.  The common
    ``d*log(2*pi)`` term cancels during normalization and is omitted.  Passing
    ``None`` is appropriate only when the innovation covariance determinant is
    shared across modes.
    """

    prior = _as_probability_vector(weights, name="weights")
    mahal = np.asarray(mahalanobis, dtype=np.float64).reshape(-1)
    if mahal.shape != prior.shape:
        raise ValueError("mahalanobis must have one value per mode")
    if not np.isfinite(mahal).all() or np.any(mahal < 0.0):
        raise ValueError("mahalanobis must be finite and non-negative")
    if not math.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and non-negative")
    if not math.isfinite(mahalanobis_clip) or mahalanobis_clip <= 0.0:
        raise ValueError("mahalanobis_clip must be finite and positive")

    if innovation_logdet is None:
        logdet = np.zeros_like(mahal)
    else:
        logdet = np.asarray(innovation_logdet, dtype=np.float64).reshape(-1)
        if logdet.shape != prior.shape or not np.isfinite(logdet).all():
            raise ValueError("innovation_logdet must be finite and match modes")

    clipped_mahal = np.minimum(mahal, mahalanobis_clip)
    log_likelihood = -0.5 * (clipped_mahal + logdet)
    posterior = normalize_log_weights(np.log(prior) + eta * log_likelihood)
    return apply_probability_floor(posterior, probability_floor)


def moment_match_gaussians(
    weights: Sequence[float],
    states: Sequence[np.ndarray],
    covariances: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Moment-match a Gaussian mixture without mixing its source modes."""

    probabilities = _as_probability_vector(weights, name="weights")
    if len(states) != probabilities.size or len(covariances) != probabilities.size:
        raise ValueError("states/covariances must have one entry per mode")
    state_array = np.asarray(states, dtype=np.float64)
    covariance_array = np.asarray(covariances, dtype=np.float64)
    if state_array.ndim != 2:
        raise ValueError("states must have shape [modes, state_dim]")
    dimension = int(state_array.shape[1])
    if covariance_array.shape != (probabilities.size, dimension, dimension):
        raise ValueError("covariances must have shape [modes, state_dim, state_dim]")
    if not np.isfinite(state_array).all() or not np.isfinite(covariance_array).all():
        raise ValueError("states and covariances must be finite")

    mean = np.sum(probabilities[:, None] * state_array, axis=0)
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    for probability, state, mode_covariance in zip(
        probabilities, state_array, covariance_array
    ):
        delta = state - mean
        covariance += probability * (mode_covariance + np.outer(delta, delta))
    covariance = 0.5 * (covariance + covariance.T)
    return mean, covariance


@dataclass(frozen=True)
class ModeProjection:
    """One mode's hit-plane projection."""

    state: np.ndarray
    covariance: np.ndarray
    time_s: float


@dataclass(frozen=True)
class FusedProjection:
    available: bool
    state: np.ndarray | None = None
    covariance: np.ndarray | None = None
    time_s: float = math.nan
    reason: str = ""


def fuse_mode_projections(
    weights: Sequence[float],
    projections: Sequence[ModeProjection | None],
    *,
    clamp_low: Sequence[float] | None = None,
    clamp_high: Sequence[float] | None = None,
) -> FusedProjection:
    """Fuse projections only after projecting every positive-weight mode.

    A failed projection from *any* positive-weight mode makes the bank output
    unavailable.  Clamps are applied to the fused state, never to individual
    modes, so mode disagreement remains represented in the matched covariance.
    """

    probabilities = _as_probability_vector(weights, name="weights")
    if len(projections) != probabilities.size:
        raise ValueError("projections must have one entry per mode")
    for index, (probability, projection) in enumerate(zip(probabilities, projections)):
        if probability > 0.0 and projection is None:
            return FusedProjection(
                available=False, reason=f"mode_{index}_projection_unavailable"
            )

    active = [
        (probability, projection)
        for probability, projection in zip(probabilities, projections)
        if probability > 0.0 and projection is not None
    ]
    if not active:
        return FusedProjection(available=False, reason="no_positive_weight_mode")
    active_weights = np.asarray([item[0] for item in active], dtype=np.float64)
    active_weights /= float(active_weights.sum())
    states = [np.asarray(item[1].state, dtype=np.float64) for item in active]
    covariances = [
        np.asarray(item[1].covariance, dtype=np.float64) for item in active
    ]
    times = np.asarray([item[1].time_s for item in active], dtype=np.float64)
    if not np.isfinite(times).all():
        return FusedProjection(available=False, reason="nonfinite_projection_time")
    try:
        state, covariance = moment_match_gaussians(
            active_weights, states, covariances
        )
    except ValueError as error:
        return FusedProjection(available=False, reason=f"invalid_projection:{error}")

    if (clamp_low is None) != (clamp_high is None):
        raise ValueError("clamp_low and clamp_high must be supplied together")
    if clamp_low is not None and clamp_high is not None:
        low = np.asarray(clamp_low, dtype=np.float64).reshape(-1)
        high = np.asarray(clamp_high, dtype=np.float64).reshape(-1)
        if low.shape != state.shape or high.shape != state.shape:
            raise ValueError("clamp bounds must match projected state")
        if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high):
            raise ValueError("clamp bounds must be finite and ordered")
        state = np.clip(state, low, high)

    return FusedProjection(
        available=True,
        state=state,
        covariance=covariance,
        time_s=float(active_weights @ times),
        reason="valid",
    )


@dataclass(frozen=True)
class StaticModeBankConfig:
    mode_ch: np.ndarray = field(default_factory=lambda: DEFAULT_MODE_CH.copy())
    prior: np.ndarray = field(default_factory=lambda: DEFAULT_MODE_PRIOR.copy())
    eta: float = 0.25
    mahalanobis_clip: float = 16.0
    probability_floor: float = 0.02
    bounce_velocity_std: float = 0.0

    def __post_init__(self) -> None:
        mode_ch = np.asarray(self.mode_ch, dtype=np.float64).reshape(-1).copy()
        prior = _as_probability_vector(self.prior, name="prior")
        if mode_ch.shape != prior.shape or not np.isfinite(mode_ch).all():
            raise ValueError("mode_ch must be finite and match prior")
        if np.any(mode_ch <= 0.0):
            raise ValueError("mode_ch must be positive")
        if not np.array_equal(mode_ch, DEFAULT_MODE_CH):
            raise ValueError("static mode bank contract requires Ch=[0.60,0.65,0.70]")
        if not np.array_equal(prior, DEFAULT_MODE_PRIOR):
            raise ValueError("static mode bank contract requires prior=[0.25,0.50,0.25]")
        if self.eta != 0.25:
            raise ValueError("static mode bank contract requires eta=0.25")
        if self.mahalanobis_clip != 16.0:
            raise ValueError("static mode bank contract requires Mahalanobis clip=16")
        if self.probability_floor != 0.02:
            raise ValueError("static mode bank contract requires probability floor=0.02")
        if self.bounce_velocity_std != 0.0:
            raise ValueError("static mode bank contract requires bounce_velocity_std=0")
        # Frozen dataclass + ndarray otherwise permits caller-side mutation.
        mode_ch.setflags(write=False)
        prior.setflags(write=False)
        object.__setattr__(self, "mode_ch", mode_ch)
        object.__setattr__(self, "prior", prior)


class StaticTableBounceModeBank:
    """Per-ball probability state for the fixed table-bounce mode bank."""

    def __init__(self, config: StaticModeBankConfig | None = None):
        self.config = config or StaticModeBankConfig()
        self.weights = self.config.prior.copy()
        self.table_event_seen = np.zeros(self.config.mode_ch.size, dtype=bool)

    @property
    def mode_ch(self) -> np.ndarray:
        """A copy prevents accidental mode mutation/Markov replacement."""

        return self.config.mode_ch.copy()

    def reset(self) -> None:
        self.weights = self.config.prior.copy()
        self.table_event_seen.fill(False)

    def reacquire(self) -> None:
        """A new causal track starts a new ball and restores the prior."""

        self.reset()

    def update_weights(
        self,
        *,
        accepted_by_shared_gate: bool,
        mahalanobis: Sequence[float],
        innovation_logdet: Sequence[float] | None = None,
        table_event_by_mode: Sequence[bool] | None = None,
    ) -> np.ndarray:
        """Latch table events, then conditionally apply one evidence update."""

        if table_event_by_mode is not None:
            events = np.asarray(table_event_by_mode, dtype=bool).reshape(-1)
            if events.shape != self.table_event_seen.shape:
                raise ValueError("table_event_by_mode must have one value per mode")
            self.table_event_seen |= events
        if not accepted_by_shared_gate or not bool(np.any(self.table_event_seen)):
            return self.weights.copy()
        self.weights = tempered_bayesian_weight_update(
            self.weights,
            mahalanobis,
            innovation_logdet,
            eta=self.config.eta,
            mahalanobis_clip=self.config.mahalanobis_clip,
            probability_floor=self.config.probability_floor,
        )
        return self.weights.copy()

    def matched_posterior(
        self, states: Sequence[np.ndarray], covariances: Sequence[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        return moment_match_gaussians(self.weights, states, covariances)

    def project_and_fuse(
        self,
        projectors: Sequence[Callable[[], ModeProjection | None]],
        *,
        clamp_low: Sequence[float] | None = None,
        clamp_high: Sequence[float] | None = None,
    ) -> FusedProjection:
        """Run each mode's projector independently, then fuse its result."""

        if len(projectors) != self.weights.size:
            raise ValueError("projectors must have one entry per mode")
        projections = [projector() for projector in projectors]
        return fuse_mode_projections(
            self.weights,
            projections,
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )
