#!/usr/bin/env python3
"""C++-equivalent actor gate used only by offline AEKF replay."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


GRAVITY = 9.81
TABLE_BOUNCE_Z = 0.78
BALL_DRAG_K = 0.09910893224020435


@dataclass(frozen=True)
class ReplayGateConfig:
    own_x_lo: float = -1.37
    own_x_hi: float = 0.0
    y_abs: float = 0.35
    z_min: float = 0.75
    z_max: float = 2.6
    x_max: float = 1.65
    speed_max: float = 15.0
    vx_away: float = -0.50
    hit_plane_x: float = -1.243
    behind_margin: float = 0.05
    bounce_vz_down: float = 0.30
    bounce_vz_up: float = 0.05
    bounce_near_table: float = 0.15
    confirm_frames: int = 1
    coast_frames: int = 5


@dataclass(frozen=True)
class ReplayGateOutput:
    live: bool
    engaged: bool
    reason: str
    first_bounce_x: float
    own_bounces: int
    live_run: int
    dead_run: int


class ReplayBallValidityGate:
    """Transcription of ``a1_policy_bridge_cpp.cpp::BallValidityGate``.

    The deployed C++ currently never sets ``hit_seen_`` true, so this replay
    intentionally omits a synthetic paddle-contact transition.
    """

    def __init__(self, config: ReplayGateConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.previous_vz: float | None = None
        self.own_bounces = 0
        self.live_run = 0
        self.dead_run = 0
        self.engaged = False

    @staticmethod
    def _finite(values: np.ndarray) -> bool:
        return bool(np.isfinite(values).all())

    @staticmethod
    def predicted_first_bounce_x(position: np.ndarray, velocity: np.ndarray) -> float:
        position = np.asarray(position, dtype=np.float64).reshape(3)
        velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
        if not (
            ReplayBallValidityGate._finite(position)
            and ReplayBallValidityGate._finite(velocity)
        ):
            return math.nan
        a = -0.5 * GRAVITY
        b = float(velocity[2])
        c = float(position[2] - TABLE_BOUNCE_Z)
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            return math.nan
        root = math.sqrt(discriminant)
        roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
        positive = [value for value in roots if value > 1.0e-4]
        if not positive:
            return math.nan
        time_s = max(positive)
        vx = float(velocity[0])
        dx = (
            math.copysign(
                math.log1p(BALL_DRAG_K * abs(vx) * time_s) / BALL_DRAG_K,
                vx,
            )
            if BALL_DRAG_K > 1.0e-8
            else vx * time_s
        )
        return float(position[0] + dx)

    def _update_bounces(self, position: np.ndarray, velocity: np.ndarray) -> None:
        if self.previous_vz is None or not (
            self._finite(position) and self._finite(velocity)
        ):
            return
        config = self.config
        if (
            self.previous_vz < -config.bounce_vz_down
            and velocity[2] > config.bounce_vz_up
            and position[2] < TABLE_BOUNCE_Z + config.bounce_near_table
            and config.own_x_lo <= position[0] <= config.own_x_hi
        ):
            self.own_bounces += 1

    def _classify(
        self, position: np.ndarray, velocity: np.ndarray, first_bounce_x: float
    ) -> tuple[bool, str]:
        config = self.config
        if not (self._finite(position) and self._finite(velocity)):
            return False, "nonfinite"
        if float(np.linalg.norm(velocity)) > config.speed_max:
            return False, "speed"
        if (
            abs(float(position[1])) > config.y_abs
            or position[2] > config.z_max
            or position[0] > config.x_max
        ):
            return False, "out_volume"
        if position[0] < config.hit_plane_x - config.behind_margin:
            return False, "behind_hit_plane"
        if velocity[0] > config.vx_away:
            return False, "moving_away"
        if position[2] < config.z_min:
            return False, "low_or_dead"
        if self.own_bounces >= 2:
            return False, "double_bounce"
        if self.own_bounces == 0:
            if not math.isfinite(first_bounce_x):
                return False, "no_table_bounce"
            if not config.own_x_lo <= first_bounce_x <= config.own_x_hi:
                return False, "first_bounce_out"
        return True, "valid"

    def update(self, position: np.ndarray, velocity: np.ndarray) -> ReplayGateOutput:
        position = np.asarray(position, dtype=np.float64).reshape(3)
        velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
        self._update_bounces(position, velocity)
        first_bounce_x = self.predicted_first_bounce_x(position, velocity)
        live, reason = self._classify(position, velocity, first_bounce_x)
        if live:
            self.live_run += 1
            self.dead_run = 0
        else:
            self.dead_run += 1
            self.live_run = 0
        if not self.engaged and self.live_run >= max(1, self.config.confirm_frames):
            self.engaged = True
        if self.engaged and self.dead_run >= max(1, self.config.coast_frames):
            self.engaged = False
        self.previous_vz = float(velocity[2]) if np.isfinite(velocity[2]) else None
        return ReplayGateOutput(
            live=live,
            engaged=self.engaged,
            reason=reason,
            first_bounce_x=first_bounce_x,
            own_bounces=self.own_bounces,
            live_run=self.live_run,
            dead_run=self.dead_run,
        )
