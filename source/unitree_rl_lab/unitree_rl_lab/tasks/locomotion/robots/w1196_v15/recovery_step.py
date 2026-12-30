"""Reward one load-bearing foot placement that recaptures a disturbed standing W1196."""
import math

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply


class RecoveryLanding(ManagerTermBase):
    """Compare the new support area to the pre-push area at the *same* capture point."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset_cfg, sensor_cfg = cfg.params['asset_cfg'], cfg.params['sensor_cfg']
        self.robot = env.scene[asset_cfg.name]
        self.sensor = env.scene[sensor_cfg.name]
        self.feet = asset_cfg.body_ids
        feet = [self.robot.body_names[i] for i in self.feet]
        contacts = {self.sensor.body_names[i]: i for i in sensor_cfg.body_ids}
        if set(feet) != {'Link_L6', 'Link_R6'} or set(contacts) != set(feet):
            raise ValueError(f'Expected both W1196 soles, got {feet} / {contacts}')
        self.contacts = [contacts[name] for name in feet]
        self.gravity = abs(env.cfg.sim.gravity[2])
        self.weight = self.robot.data.default_mass.sum(1).to(env.device) * self.gravity
        # Inset outline from the six W1196 sole capsules, in each Link_6 frame.
        outline = [(-.038, -.010), (-.020, -.038), (.130, -.038), (.151, -.010),
                   (.151, .010), (.130, .038), (-.020, .038), (-.038, .010)]
        self.outline = self.weight.new_tensor([(x, y, -.015) for x, y in outline])
        angles = torch.arange(16, device=env.device) * (math.pi / 8.)
        self.normals = torch.stack((angles.cos(), angles.sin()), dim=1)
        self.air_min = max(2, round(.04 / env.step_dt))
        self.load_min = max(2, round(.06 / env.step_dt))
        self.swing_max = round(.6 / env.step_dt)
        self.risk_grace = round(.25 / env.step_dt)
        self.catch_grace = round(2. / env.step_dt)
        n = env.num_envs
        z = self.weight.new_zeros
        self.in_window = z(n, dtype=torch.bool)
        self.armed = torch.zeros_like(self.in_window)
        self.closed = torch.zeros_like(self.in_window)
        self.seen_ground = z((n, 2), dtype=torch.bool)
        self.last_center = z((n, 2, 3))
        self.last_extent = z((n, 2, len(self.normals)))
        self.anchor_center = torch.zeros_like(self.last_center)
        self.anchor_foot_extent = torch.zeros_like(self.last_extent)
        self.flight_ticks = z(n, dtype=torch.long)
        self.direction = z((n, 2))
        self.threat_capture = z((n, 2))
        self.lift_center = torch.zeros_like(self.last_center)
        self.air_ticks = z((n, 2), dtype=torch.long)
        self.age = torch.zeros_like(self.air_ticks)
        self.load_ticks = torch.zeros_like(self.air_ticks)
        self.qualified = torch.zeros_like(self.seen_ground)

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        self.in_window[rows] = False
        self.armed[rows] = False
        self.closed[rows] = False
        self.flight_ticks[rows] = 0
        self.seen_ground[rows] = False
        self.qualified[rows] = False
        self.air_ticks[rows] = self.load_ticks[rows] = self.age[rows] = 0

    def __call__(self, env, asset_cfg, sensor_cfg):
        data = self.robot.data
        force = self.sensor.data.net_forces_w[:, self.contacts, 2] / self.weight[:, None]
        loaded = force > .20
        origin = env.scene.env_origins
        quat = data.body_link_quat_w[:, self.feet, None, :]
        quat = quat.expand(-1, -1, len(self.outline), -1)
        corners = (data.body_link_pos_w[:, self.feet, None, :] - origin[:, None, None, :]
                   + quat_apply(quat, self.outline.expand(*quat.shape[:-1], 3)))
        floor = corners[..., 2].amin(2)
        center = torch.cat((corners[..., :2].mean(2), floor.unsqueeze(-1)), dim=-1)
        low = corners[..., 2] <= floor.unsqueeze(-1) + .012
        projection = corners[..., :2] @ self.normals.T
        extent = projection.masked_fill(~low[..., None], -torch.inf).amax(2)

        weight = env._v14_mass_fractions
        com = ((data.body_com_pos_w - origin[:, None]) * weight).sum(1)
        vel = (data.body_com_lin_vel_w * weight).sum(1)
        height = (com[:, 2] - floor.amin(1)).clamp(.12, .65)
        capture = com[:, :2] + vel[:, :2] * (height / self.gravity).sqrt()[:, None]
        projected_capture = capture @ self.normals.T

        # Event manager applies the wrench or delta-v after the preceding reward tick.
        # Freeze the last loaded patch of *both* feet, before any induced unloading.
        release = env._v15_disturbance_release_tick
        since_release = env.common_step_counter - release
        window = (release >= 0) & (since_release <= self.catch_grace)
        fresh = window & ~self.in_window
        self.anchor_foot_extent = torch.where(fresh[:, None, None], self.last_extent, self.anchor_foot_extent)
        self.anchor_center = torch.where(fresh[:, None, None], self.last_center, self.anchor_center)
        self.closed = torch.where(fresh, ~self.seen_ground.all(1), self.closed)
        self.closed |= window & (data.projected_gravity_b[:, 2] > -math.cos(math.radians(20.)))
        self.flight_ticks = torch.where(window & (force < .08).all(1), self.flight_ticks + 1, 0)
        self.closed |= self.flight_ticks >= self.air_min
        open_window = window & ~self.closed
        outside, axis = (projected_capture - self.anchor_foot_extent.amax(1)).max(1)
        self.armed &= open_window & ~fresh
        first_loss = open_window & ~self.armed & (since_release <= self.risk_grace) & (outside > .005)
        self.direction = torch.where(first_loss[:, None], self.normals[axis], self.direction)
        self.armed |= first_loss
        # Keep the worst pre-touchdown XCoM along the original loss direction. A
        # prompt correction can recenter the live XCoM before three loaded samples.
        farther = ((capture - self.threat_capture) * self.direction).sum(1) > 0.
        awaiting_contact = (since_release <= self.risk_grace) | (force < .08).any(1)
        update_threat = first_loss | (self.armed & awaiting_contact & farther & (outside > .005))
        self.threat_capture = torch.where(update_threat[:, None], capture, self.threat_capture)

        unload = (force < .08) & (force.flip(1) > .45) & open_window[:, None]
        first_air = unload & (self.air_ticks == 0)
        self.lift_center = torch.where(first_air[..., None], self.last_center, self.lift_center)
        self.air_ticks = torch.where(unload, self.air_ticks + 1, 0)
        self.age = torch.where(first_air, 1, torch.where(self.age > 0, self.age + 1, 0))
        self.qualified &= open_window[:, None] & ~first_air & (self.age <= self.swing_max)
        lifted = floor > self.lift_center[..., 2] + .005
        self.qualified |= (self.air_ticks >= self.air_min) & lifted & (self.age <= self.swing_max)
        self.load_ticks = torch.where(self.qualified & loaded, self.load_ticks + 1, 0)
        landed = self.load_ticks >= self.load_min

        movement = ((center[..., :2] - self.lift_center[..., :2]) * self.direction[:, None]).sum(2)
        from_anchor = ((center[..., :2] - self.anchor_center[..., :2]) * self.direction[:, None]).sum(2)
        placed = landed & (movement >= .03) & (from_anchor >= .03)
        # Holding XCoM fixed isolates the support improvement made by the new placement.
        # Allow single or double support at touchdown, and give no credit to a sliding
        # stance foot: only the loaded swing foot may extend the counterfactual polygon.
        other_extent = extent.flip(1).masked_fill(~loaded.flip(1)[..., None], -torch.inf)
        new_extent = torch.maximum(extent, other_extent)
        # The old footprint of the swing foot + the other foot at its *present* position
        # controls for any simultaneous movement of the stance foot.
        old_extent = torch.maximum(self.anchor_foot_extent, other_extent)
        baseline = self.anchor_foot_extent.amax(1)
        def gain_at(projection):
            before = (projection[:, None] - old_extent).amax(2).clamp_min(0.)
            initial = (projection - baseline).amax(1).clamp_min(0.)
            after = (projection[:, None] - new_extent).amax(2).clamp_min(0.)
            return torch.minimum(before, initial[:, None]) - after

        live_gain = gain_at(projected_capture)
        gain = torch.maximum(live_gain, gain_at(self.threat_capture @ self.normals.T))
        good = placed & self.armed[:, None] & (gain >= .005) & (live_gain >= -.005)
        score = torch.where(good, (gain / .04).clamp(0., 1.), 0.).amax(1)
        self.closed |= score > 0
        self.qualified &= ~landed
        self.age = torch.where((~open_window[:, None]) | landed, 0, self.age)
        self.in_window.copy_(window)
        self.last_extent = torch.where(loaded[..., None], extent, self.last_extent)
        self.last_center = torch.where(loaded[..., None], center, self.last_center)
        self.seen_ground |= loaded
        return score / env.step_dt  # RewardManager integrates rates with dt once.
