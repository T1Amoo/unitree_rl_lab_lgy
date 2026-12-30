"""Low-speed command generators for the current and historical W1196 V16 runs."""
import math

import torch
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.utils.math import wrap_to_pi

from ..w1196_v14.commands import FrameBalancedVelocityCommand
from .handoff_coverage import HandoffCoverage


def sample_moving_commands(count, device, max_speed=.30, max_yaw=.50):
    """Axis-aligned, oblique, and pure yaw trials; cap the norm even on diagonals."""
    draw = torch.rand(count, 5, device=device)
    category = draw[:, 0]
    sign = torch.where(draw[:, 1] < .5, -1., 1.)
    speed = .05 + (max_speed - .05) * draw[:, 2]
    angle = 2. * math.pi * draw[:, 1]
    result = torch.stack((speed * angle.cos(), speed * angle.sin(), torch.zeros_like(speed)), dim=1)
    fore_aft = category < .35
    lateral = (category >= .35) & (category < .65)
    pure_yaw = category >= .88
    result[:, 0] = torch.where(fore_aft, sign * speed, result[:, 0])
    result[:, 1] = torch.where(lateral, sign * speed, result[:, 1])
    result[:, 0].masked_fill_(lateral | pure_yaw, 0.)
    result[:, 1].masked_fill_(fore_aft | pure_yaw, 0.)
    # 15% of translations also include a turn; pure motions remain frequent.
    turning = pure_yaw | (draw[:, 3] < .15)
    yaw_sign = torch.where(draw[:, 4] < .5, -1., 1.)
    magnitude = .10 + (max_yaw - .10) * (2. * draw[:, 4] - 1.).abs()
    result[:, 2] = torch.where(turning, yaw_sign * magnitude, 0.)
    return result


class LowSpeedVelocityCommand(FrameBalancedVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_applied = torch.zeros_like(self.vel_command_b)
        self.handoff_coverage = HandoffCoverage()

    def _resample_command(self, env_ids):
        standing = self._standing_slots(env_ids)
        moving_cmd = sample_moving_commands(len(env_ids), self.device, self.cfg.ranges.lin_vel_x[1],
                                            self.cfg.ranges.ang_vel_z[1])
        self.vel_command_b[env_ids] = moving_cmd.masked_fill(standing[:, None], 0.)
        self.is_standing_env[env_ids] = standing

    def _update_command(self):
        standing = self._standing_slots(slice(None))
        leaving_stand = (self.is_standing_env & ~standing).nonzero().flatten()
        self._resample(leaving_stand)
        self.is_standing_env.copy_(standing)
        UniformVelocityCommand._update_command(self)
        self.handoff_coverage.update(self._env, self.previous_applied, self.vel_command_b)
        self.previous_applied.copy_(self.vel_command_b)
        log = self._env.extras.get('log')
        if log is not None:
            log['V16_sampling/zero_command_frame_fraction'] = standing.float().mean()

    def standing_age(self):
        phase = (self.phase_offset + self._env.common_step_counter) % self.cycle_steps
        return phase * self._env.step_dt


def configure_leggedlab_commands(cmd):
    """One command per ten-second block, with a sampled world heading and a bounded planar speed."""
    cmd.class_type = LeggedLabVelocityCommand
    cmd.rel_standing_envs = .20
    cmd.resampling_time_range = (10., 10.)
    cmd.heading_command = True
    cmd.rel_heading_envs = 1.
    cmd.heading_control_stiffness = .50 / math.pi
    for ranges in (cmd.ranges, cmd.limit_ranges):
        ranges.lin_vel_x = ranges.lin_vel_y = (-.30, .30)
        ranges.ang_vel_z = (-.50, .50)
        ranges.heading = (-math.pi, math.pi)


def sample_planar_commands(count, x_range, y_range, device):
    """Scale a uniform disk per half-axis, preserving direction probabilities at the new limits."""
    draw = torch.rand(count, 2, device=device)
    radius = x_range[1]
    speed = radius * draw[:, 0].sqrt()
    angle = (2. * math.pi) * draw[:, 1]
    x, y = speed * angle.cos(), speed * angle.sin()
    if -x_range[0] != radius:
        x = torch.where(x < 0., x * (-x_range[0] / radius), x)
    if y_range != (-radius, radius):
        y = y * torch.where(y < 0., -y_range[0] / radius, y_range[1] / radius)
    return torch.stack((x, y), dim=-1)


class LeggedLabVelocityCommand(UniformVelocityCommand):
    """Sample translation and world heading, then update yaw from the current heading at each step."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.standing_since = torch.zeros_like(self.command_counter)
        self.previous_applied = torch.zeros_like(self.vel_command_b)
        self.handoff_coverage = HandoffCoverage()

    def _apply_heading_and_stand(self, env_ids):
        heading_error = wrap_to_pi(self.heading_target[env_ids] - self.robot.data.heading_w[env_ids])
        yaw_rate = (self.cfg.heading_control_stiffness * heading_error).clamp(*self.cfg.ranges.ang_vel_z)
        self.vel_command_b[env_ids, 2] = yaw_rate
        self.vel_command_b[env_ids] = self.vel_command_b[env_ids].masked_fill(
            self.is_standing_env[env_ids, None], 0.)

    def _resample_command(self, env_ids):
        count = len(env_ids)
        ranges = self.cfg.ranges
        self.vel_command_b[env_ids, :2] = sample_planar_commands(count, ranges.lin_vel_x, ranges.lin_vel_y, self.device)
        self.heading_target[env_ids] = torch.empty(count, device=self.device).uniform_(*self.cfg.ranges.heading)
        self.is_heading_env[env_ids] = True
        standing = torch.rand(count, device=self.device) < self.cfg.rel_standing_envs
        starts_standing = standing & (~self.is_standing_env[env_ids] | (self.command_counter[env_ids] == 0))
        self.standing_since[env_ids] = torch.where(
            starts_standing, self._env.common_step_counter, self.standing_since[env_ids])
        self.is_standing_env[env_ids] = standing
        self._apply_heading_and_stand(env_ids)

    def _update_command(self):
        self._apply_heading_and_stand(slice(None))
        self.handoff_coverage.update(self._env, self.previous_applied, self.vel_command_b)
        self.previous_applied.copy_(self.vel_command_b)
        log = self._env.extras.get('log')
        if log is not None:
            log['V16_sampling/zero_command_frame_fraction'] = self.is_standing_env.float().mean()

    def standing_age(self):
        elapsed = (self._env.common_step_counter - self.standing_since) * self._env.step_dt
        return torch.where(self.is_standing_env, elapsed, 0.)
