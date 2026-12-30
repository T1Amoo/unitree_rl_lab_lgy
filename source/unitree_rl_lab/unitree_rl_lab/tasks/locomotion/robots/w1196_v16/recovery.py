"""A graded, risk-triggered foot-placement reward with up to two credited catches."""
import torch
from isaaclab.utils.math import quat_apply

from ..w1196_v15.recovery_step import RecoveryLanding
from ..w1196_v14.disturbances import relaxation
from .standing import is_standing


class PhaseFreeRecovery(RecoveryLanding):
    """Retain V15's sole-polygon XCoM and loaded-foot counterfactual touchdown test."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.last_release = torch.full_like(self.flight_ticks, -1)
        self.eligible = torch.zeros_like(self.closed)
        self.landings = torch.zeros_like(self.flight_ticks)
        self.best_progress = torch.zeros_like(self.weight)
        self.center_offset = self.outline.mean(0)
        self.initial_risk_grace = self.risk_grace
        self.followup_risk_grace = round(.75 / env.step_dt)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.last_release[ids] = -1
        self.eligible[ids] = False
        self.landings[ids] = 0
        self.best_progress[ids] = 0.

    def __call__(self, env, asset_cfg, sensor_cfg):
        # Only a recorded external input while the command is zero opens a catch.
        release = env._v15_disturbance_release_tick
        new_event = (release >= 0) & (release != self.last_release)
        self.eligible = (self.eligible | new_event) & is_standing(env)
        self.in_window &= ~new_event
        self.landings.masked_fill_(new_event, 0)
        self.best_progress.masked_fill_(new_event, 0.)
        self.last_release.copy_(release)

        self.risk_grace = torch.where(self.landings == 1, self.followup_risk_grace, self.initial_risk_grace)
        landing = super().__call__(env, asset_cfg, sensor_cfg) * env.step_dt
        landed = (landing > 0.) & self.eligible
        # A real clear/unload under the opposite loaded leg, followed by outward
        # advancement along the XCoM loss direction, provides a bounded dense signal.
        data = self.robot.data
        quat = data.body_link_quat_w[:, self.feet]
        center = data.body_link_pos_w[:, self.feet] - env.scene.env_origins[:, None]
        center = center + quat_apply(quat, self.center_offset.expand_as(center))
        ahead = ((center[..., :2] - self.lift_center[..., :2]) * self.direction[:, None]).sum(2)
        swing = self.qualified & (self.air_ticks >= self.air_min)
        directional = (.2 + .8 * (ahead / .04).clamp(0., 1.)) * swing
        progress = directional.amax(1) * self.eligible * self.armed * (~self.closed)
        credit = (progress - self.best_progress).clamp_min(0.)
        self.best_progress = torch.maximum(self.best_progress, progress)
        self.landings += landed
        second = landed & (self.landings == 1)
        # Reopen only after a genuine touchdown. A second catch has to improve
        # the *new* stance polygon and pass the same direction/load checks.
        self.anchor_foot_extent = torch.where(second[:, None, None], self.last_extent, self.anchor_foot_extent)
        self.anchor_center = torch.where(second[:, None, None], self.last_center, self.anchor_center)
        self.armed &= ~second
        self.closed &= ~second
        self.closed |= ~self.eligible
        self.best_progress.masked_fill_(second, 0.)
        # Penalize an XCoM outside the actually loaded sole polygon during recovery.
        # A toe-loaded but viable quiet stance should not be driven to step merely
        # because the XCoM is ahead of the straight line connecting the two ankles.
        weight = env._v14_mass_fractions
        origin = env.scene.env_origins
        com = ((data.body_com_pos_w - origin[:, None]) * weight).sum(1)
        velocity = (data.body_com_lin_vel_w * weight).sum(1)
        load = self.sensor.data.net_forces_w[:, self.contacts, 2] > (.20 * self.weight[:, None])
        floor = self.last_center[..., 2].masked_fill(~load, torch.inf).amin(1)
        height = (com[:, 2] - floor).clamp(.12, .65)
        xcom = com[:, :2] + velocity[:, :2] * (height / self.gravity).sqrt()[:, None]
        support = self.last_extent.masked_fill(~load[..., None], -torch.inf).amax(1)
        deficit = (((xcom @ self.normals.T) - support).amax(1) / .10).clamp(0., 1.)
        # Only exogenously disturbed zero-command frames pay this continuous cost.
        support_cost = deficit * self.eligible * relaxation(env)
        return (landing * self.eligible + .12 * credit) / env.step_dt - support_cost
