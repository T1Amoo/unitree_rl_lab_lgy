#!/usr/bin/env python3
"""Strict offline ODE fit for one observed table-tennis table bounce.

The module deliberately has no ROS, deployment, or project-data dependency.  A
single bounce is represented by one shared impact position and two independent
impact velocities.  Free flight on both sides follows the same quadratic-drag
ODE; pre-impact observations are reached by integrating backwards from the
impact state.

The impact point is constrained to ``z == table_z`` by construction.  Thus the
reported position discontinuity is exactly zero (up to floating-point
round-off), rather than a soft residual that an optimizer may trade away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import least_squares


DEFAULT_GRAVITY = 9.81
DEFAULT_DRAG_K = 0.09910893224020435


@dataclass(frozen=True)
class BounceFitConfig:
    """Numerical and quality settings for :func:`fit_table_bounce`."""

    gravity: float = DEFAULT_GRAVITY
    drag_k: float = DEFAULT_DRAG_K
    rk4_max_step_s: float = 0.002
    robust_loss: str = "huber"
    robust_f_scale_m: float = 0.006
    max_fit_rmse_m: float = 0.035
    max_speed_mps: float = 15.0
    min_side_samples: int = 3
    min_side_span_s: float = 0.025
    event_time_margin_s: float = 1.0e-6
    max_nfev: int = 1000


@dataclass(frozen=True)
class BounceFitResult:
    """Joint impact fit and diagnostics for one trajectory.

    ``success`` includes both the optimizer status and the configured RMSE
    quality threshold.  ``optimizer_success`` is retained so callers can tell
    a numerically failed fit from a converged but poor physical fit.
    """

    success: bool
    optimizer_success: bool
    message: str
    nfev: int
    gravity: float
    drag_k: float
    bounce_time_s: float
    bounce_position_m: np.ndarray
    velocity_pre_mps: np.ndarray
    velocity_post_mps: np.ndarray
    velocity_jump_mps: np.ndarray
    velocity_jump_norm_mps: float
    position_discontinuity_m: float
    table_height_error_m: float
    pre_rmse_m: float
    post_rmse_m: float
    total_rmse_m: float
    pre_axis_rmse_m: np.ndarray
    post_axis_rmse_m: np.ndarray
    pre_max_error_m: float
    post_max_error_m: float
    cost: float


def _validate_physics(gravity: float, drag_k: float, max_step_s: float) -> None:
    if not math.isfinite(gravity) or gravity <= 0.0:
        raise ValueError("gravity must be finite and positive")
    if not math.isfinite(drag_k) or drag_k < 0.0:
        raise ValueError("drag_k must be finite and non-negative")
    if not math.isfinite(max_step_s) or max_step_s <= 0.0:
        raise ValueError("max_step_s must be finite and positive")


def _derivative(state: np.ndarray, gravity: float, drag_k: float) -> np.ndarray:
    velocity = state[3:]
    acceleration = np.array([0.0, 0.0, -gravity], dtype=np.float64)
    acceleration -= drag_k * float(np.linalg.norm(velocity)) * velocity
    return np.r_[velocity, acceleration]


def rk4_propagate(
    state: Sequence[float] | np.ndarray,
    dt_s: float,
    *,
    gravity: float = DEFAULT_GRAVITY,
    drag_k: float = DEFAULT_DRAG_K,
    max_step_s: float = 0.002,
) -> np.ndarray:
    """Propagate a six-dimensional free-flight state by signed ``dt_s``.

    Negative ``dt_s`` performs the reverse-time integration needed to predict
    pre-impact observations from an impact state.  No collision is applied by
    this function.
    """

    _validate_physics(gravity, drag_k, max_step_s)
    value = np.asarray(state, dtype=np.float64).copy()
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("state must be a finite length-6 vector")
    if not math.isfinite(dt_s):
        raise ValueError("dt_s must be finite")
    steps = max(1, int(math.ceil(abs(float(dt_s)) / max_step_s)))
    step = float(dt_s) / steps
    for _ in range(steps):
        k1 = _derivative(value, gravity, drag_k)
        k2 = _derivative(value + 0.5 * step * k1, gravity, drag_k)
        k3 = _derivative(value + 0.5 * step * k2, gravity, drag_k)
        k4 = _derivative(value + step * k3, gravity, drag_k)
        value += step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if not np.isfinite(value).all():
            raise FloatingPointError("non-finite RK4 state")
    return value


def _as_observations(
    times: Sequence[float] | np.ndarray,
    positions: Sequence[Sequence[float]] | np.ndarray,
    *,
    label: str,
    config: BounceFitConfig,
) -> tuple[np.ndarray, np.ndarray]:
    time_array = np.asarray(times, dtype=np.float64)
    position_array = np.asarray(positions, dtype=np.float64)
    if time_array.ndim != 1 or position_array.shape != (len(time_array), 3):
        raise ValueError(f"{label}: expected times (N,) and positions (N, 3)")
    if len(time_array) < config.min_side_samples:
        raise ValueError(
            f"{label}: need at least {config.min_side_samples} observations"
        )
    if not np.isfinite(time_array).all() or not np.isfinite(position_array).all():
        raise ValueError(f"{label}: observations must be finite")
    order = np.argsort(time_array)
    time_array = time_array[order]
    position_array = position_array[order]
    if np.any(np.diff(time_array) <= 0.0):
        raise ValueError(f"{label}: source times must be strictly increasing")
    if float(np.ptp(time_array)) < config.min_side_span_s:
        raise ValueError(
            f"{label}: time span must be at least {config.min_side_span_s:.6f}s"
        )
    return time_array, position_array


def _linear_velocity(times: np.ndarray, positions: np.ndarray) -> np.ndarray:
    centered_t = times - float(np.mean(times))
    denominator = float(np.dot(centered_t, centered_t))
    if denominator <= 0.0:
        return np.zeros(3, dtype=np.float64)
    return centered_t @ positions / denominator


def _extrapolated_position(
    times: np.ndarray, positions: np.ndarray, event_time_s: float, velocity: np.ndarray
) -> np.ndarray:
    mean_t = float(np.mean(times))
    mean_position = np.mean(positions, axis=0)
    return mean_position + velocity * (event_time_s - mean_t)


def _predict_positions(
    times: np.ndarray,
    bounce_time_s: float,
    bounce_position_m: np.ndarray,
    impact_velocity_mps: np.ndarray,
    config: BounceFitConfig,
) -> np.ndarray:
    impact_state = np.r_[bounce_position_m, impact_velocity_mps]
    relative = np.asarray(times, dtype=np.float64) - bounce_time_s
    # Each call is one side of the impact.  Integrate outwards once and reuse
    # the previous state instead of restarting from impact for every sample.
    # This is mathematically equivalent for an autonomous ODE and cuts the
    # real-trace fit cost by several times.
    if np.all(relative <= 0.0):
        order = np.argsort(relative)[::-1]
    elif np.all(relative >= 0.0):
        order = np.argsort(relative)
    else:
        return np.vstack(
            [
                rk4_propagate(
                    impact_state,
                    float(dt),
                    gravity=config.gravity,
                    drag_k=config.drag_k,
                    max_step_s=config.rk4_max_step_s,
                )[:3]
                for dt in relative
            ]
        )
    predicted = np.empty((len(times), 3), dtype=np.float64)
    state = impact_state.copy()
    current_t = 0.0
    for index in order:
        target_t = float(relative[index])
        state = rk4_propagate(
            state,
            target_t - current_t,
            gravity=config.gravity,
            drag_k=config.drag_k,
            max_step_s=config.rk4_max_step_s,
        )
        predicted[index] = state[:3]
        current_t = target_t
    return predicted


def _rmse_and_max(predicted: np.ndarray, observed: np.ndarray) -> tuple[float, float]:
    vector_error = np.linalg.norm(predicted - observed, axis=1)
    return (
        float(np.sqrt(np.mean(vector_error * vector_error))),
        float(np.max(vector_error)),
    )


def fit_table_bounce(
    pre_source_times_s: Sequence[float] | np.ndarray,
    pre_positions_m: Sequence[Sequence[float]] | np.ndarray,
    post_source_times_s: Sequence[float] | np.ndarray,
    post_positions_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    seed_t_s: float,
    table_z_m: float,
    config: BounceFitConfig | None = None,
) -> BounceFitResult:
    """Jointly fit one strict table bounce with a shared impact position.

    The source-time windows must be disjoint.  The fitted event time is bounded
    strictly between the last pre-impact time and first post-impact time.  The
    returned pre/post velocities are both evaluated at that fitted event time.
    """

    config = config or BounceFitConfig()
    _validate_physics(config.gravity, config.drag_k, config.rk4_max_step_s)
    if not math.isfinite(seed_t_s) or not math.isfinite(table_z_m):
        raise ValueError("seed_t_s and table_z_m must be finite")
    pre_t, pre_position = _as_observations(
        pre_source_times_s, pre_positions_m, label="pre", config=config
    )
    post_t, post_position = _as_observations(
        post_source_times_s, post_positions_m, label="post", config=config
    )
    # Optimize a small local time offset, never an epoch-sized timestamp.
    # Finite-difference steps scale with parameter magnitude; optimizing raw
    # ~1.8e9 s epoch values makes the event-time Jacobian numerically useless.
    time_origin_s = float(seed_t_s)
    pre_local_t = pre_t - time_origin_s
    post_local_t = post_t - time_origin_s
    lower_t = float(pre_local_t[-1] + config.event_time_margin_s)
    upper_t = float(post_local_t[0] - config.event_time_margin_s)
    if not lower_t < upper_t:
        raise ValueError("pre/post source-time windows do not bracket an event")
    initial_t = float(np.clip(0.0, lower_t, upper_t))

    velocity_pre = np.clip(
        _linear_velocity(pre_local_t, pre_position),
        -config.max_speed_mps,
        config.max_speed_mps,
    )
    velocity_post = np.clip(
        _linear_velocity(post_local_t, post_position),
        -config.max_speed_mps,
        config.max_speed_mps,
    )
    point_pre = _extrapolated_position(
        pre_local_t, pre_position, initial_t, velocity_pre
    )
    point_post = _extrapolated_position(
        post_local_t, post_position, initial_t, velocity_post
    )
    initial_xy = 0.5 * (point_pre[:2] + point_post[:2])
    all_xy = np.vstack((pre_position[:, :2], post_position[:, :2]))
    xy_lower = np.min(all_xy, axis=0) - 1.0
    xy_upper = np.max(all_xy, axis=0) + 1.0

    # p_b.z is table_z by construction.  The shared p_b(x,y) makes impact
    # position continuity a hard constraint rather than an objective term.
    initial = np.r_[initial_t, initial_xy, velocity_pre, velocity_post]
    lower = np.r_[lower_t, xy_lower, [-config.max_speed_mps] * 6]
    upper = np.r_[upper_t, xy_upper, [config.max_speed_mps] * 6]

    def unpack(parameters: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        bounce_t = float(parameters[0])
        bounce_position = np.array(
            [parameters[1], parameters[2], table_z_m], dtype=np.float64
        )
        return bounce_t, bounce_position, parameters[3:6], parameters[6:9]

    def residual(parameters: np.ndarray) -> np.ndarray:
        bounce_t, bounce_position, v_pre, v_post = unpack(parameters)
        try:
            predicted_pre = _predict_positions(
                pre_local_t, bounce_t, bounce_position, v_pre, config
            )
            predicted_post = _predict_positions(
                post_local_t, bounce_t, bounce_position, v_post, config
            )
        except FloatingPointError:
            return np.full(3 * (len(pre_t) + len(post_t)), 1.0e6)
        return np.r_[
            (predicted_pre - pre_position).ravel(),
            (predicted_post - post_position).ravel(),
        ]

    optimized = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        loss=config.robust_loss,
        f_scale=config.robust_f_scale_m,
        x_scale="jac",
        max_nfev=config.max_nfev,
    )
    bounce_t, bounce_position, v_pre, v_post = unpack(optimized.x)
    predicted_pre = _predict_positions(
        pre_local_t, bounce_t, bounce_position, v_pre, config
    )
    predicted_post = _predict_positions(
        post_local_t, bounce_t, bounce_position, v_post, config
    )
    pre_rmse, pre_max = _rmse_and_max(predicted_pre, pre_position)
    post_rmse, post_max = _rmse_and_max(predicted_post, post_position)
    all_error = np.vstack(
        (predicted_pre - pre_position, predicted_post - post_position)
    )
    pre_axis_rmse = np.sqrt(
        np.mean((predicted_pre - pre_position) ** 2, axis=0)
    )
    post_axis_rmse = np.sqrt(
        np.mean((predicted_post - post_position) ** 2, axis=0)
    )
    total_rmse = float(
        np.sqrt(np.mean(np.sum(all_error * all_error, axis=1)))
    )
    velocity_jump = np.asarray(v_post - v_pre, dtype=np.float64)
    optimizer_success = bool(optimized.success and np.isfinite(optimized.x).all())
    success = bool(optimizer_success and total_rmse <= config.max_fit_rmse_m)
    message = str(optimized.message)
    if optimizer_success and not success:
        message = (
            f"optimizer converged but total RMSE {total_rmse:.6f}m exceeds "
            f"{config.max_fit_rmse_m:.6f}m; {message}"
        )
    return BounceFitResult(
        success=success,
        optimizer_success=optimizer_success,
        message=message,
        nfev=int(optimized.nfev),
        gravity=float(config.gravity),
        drag_k=float(config.drag_k),
        bounce_time_s=time_origin_s + bounce_t,
        bounce_position_m=bounce_position,
        velocity_pre_mps=np.asarray(v_pre, dtype=np.float64),
        velocity_post_mps=np.asarray(v_post, dtype=np.float64),
        velocity_jump_mps=velocity_jump,
        velocity_jump_norm_mps=float(np.linalg.norm(velocity_jump)),
        position_discontinuity_m=0.0,
        table_height_error_m=float(bounce_position[2] - table_z_m),
        pre_rmse_m=pre_rmse,
        post_rmse_m=post_rmse,
        total_rmse_m=total_rmse,
        pre_axis_rmse_m=np.asarray(pre_axis_rmse, dtype=np.float64),
        post_axis_rmse_m=np.asarray(post_axis_rmse, dtype=np.float64),
        pre_max_error_m=pre_max,
        post_max_error_m=post_max,
        cost=float(optimized.cost),
    )


def fit_drag_sensitivity(
    pre_source_times_s: Sequence[float] | np.ndarray,
    pre_positions_m: Sequence[Sequence[float]] | np.ndarray,
    post_source_times_s: Sequence[float] | np.ndarray,
    post_positions_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    seed_t_s: float,
    table_z_m: float,
    config: BounceFitConfig | None = None,
    drag_factors: Iterable[float] = (0.8, 1.0, 1.2),
) -> dict[float, BounceFitResult]:
    """Fit the same bounce at several fixed drag coefficients.

    Keys are the requested multiplicative factors; each result records the
    actual fixed ``drag_k`` used.  The drag coefficient is never optimized
    jointly with this single bounce, avoiding an under-constrained fit.
    """

    base_config = config or BounceFitConfig()
    results: dict[float, BounceFitResult] = {}
    for raw_factor in drag_factors:
        factor = float(raw_factor)
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError("drag sensitivity factors must be finite and positive")
        varied = BounceFitConfig(
            **{
                **base_config.__dict__,
                "drag_k": base_config.drag_k * factor,
            }
        )
        results[factor] = fit_table_bounce(
            pre_source_times_s,
            pre_positions_m,
            post_source_times_s,
            post_positions_m,
            seed_t_s=seed_t_s,
            table_z_m=table_z_m,
            config=varied,
        )
    return results
