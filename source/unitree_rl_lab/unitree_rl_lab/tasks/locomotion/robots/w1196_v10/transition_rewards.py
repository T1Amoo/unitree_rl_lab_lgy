"""Flat W1196 forward starts, cruise and braking; all force measurements are simulated."""
import math

import torch
from isaaclab.assets import Articulation

from . import posture_math, rewards
from .running_math import duty_from_command, periodic_score, stance_weight


class FootVelocityArticulation(Articulation):
    """Retain one control interval of post-physics samples, newest first on read."""
    def update(self, dt):
        super().update(dt)
        if not hasattr(self, "foot_velocity_history"):
            self.foot_ids, _ = self.find_bodies(["Link_R6", "Link_L6"], preserve_order=True)
            samples = getattr(self.cfg, "velocity_history_samples", 4)
            self.foot_velocity_history = torch.zeros(self.num_instances, samples, 2, 2, device=self.device)
            self.velocity_slot = 0
        self.velocity_slot = (self.velocity_slot - 1) % self.foot_velocity_history.shape[1]
        self.foot_velocity_history[:, self.velocity_slot] = self.data.body_lin_vel_w[:, self.foot_ids, :2]

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if hasattr(self, "foot_velocity_history"):
            self.foot_velocity_history[slice(None) if env_ids is None else env_ids] = 0.


def foot_samples(env, sensor_cfg):
    robot = env.scene["robot"]
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    speeds = robot.foot_velocity_history.roll(-robot.velocity_slot, dims=1).norm(dim=-1)
    return forces, speeds


def gait(env, sensor_cfg):
    forces, speeds = foot_samples(env, sensor_cfg)
    command = env.command_manager.get_term("base_velocity")
    command.record_step(forces, speeds)
    return periodic_score(rewards.phases(env), duty_from_command(command.command),
                          forces.norm(dim=-1).mean(1), speeds.mean(1))


def contact_schedule(env, sensor_cfg):
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2]
    contact = (forces > 5.).float().mean(1)
    stance = stance_weight(rewards.phases(env), duty_from_command(rewards.command(env)))
    return (stance * contact + (1. - stance) * (1. - contact)).mean(-1)


def straight_weight(command):
    return ((command[:, 0].abs() / .1).clamp(max=1.)
            * torch.exp(-(command[:, 1]/.10).square() - (command[:, 2]/.30).square()))


def toe_cost(yaw, cmd):
    delta = yaw[:, 1] - yaw[:, 0]
    delta = torch.atan2(delta.sin(), delta.cos())
    mean = yaw[:, 0] + .5 * delta
    mean = torch.atan2(mean.sin(), mean.cos())
    # Retain the existing individual bound for turns and side steps.
    each = torch.relu(yaw.abs() - .25).square().mean(-1)
    opening = (torch.relu(delta.abs() - math.radians(6.)) / math.radians(15.)).square()
    heading = (torch.relu(mean.abs() - math.radians(4.)) / math.radians(12.)).square()
    return each + straight_weight(cmd) * (.5 * opening + .25 * heading).clamp(max=4.)


def foot_heading(env, asset_cfg):
    yaw, _, _ = rewards.foot_geometry(env, asset_cfg)
    return toe_cost(yaw, rewards.command(env))


def orientation(env):
    term = env.command_manager.get_term("base_velocity")
    gravity = env.scene["robot"].data.projected_gravity_b
    pitch = gravity[:, 0].clamp(-1., 1.).asin()
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    # Positive pitch accompanies positive forward acceleration in the W1196 convention.
    lean = torch.atan(term.longitudinal_accel / 9.81)
    cost = ((pitch - lean) / math.radians(12.)).square() + (roll / math.radians(10.)).square()
    # Include post-release recovery while preserving the lateral/turning posture objective.
    weight = torch.maximum(straight_weight(term.command), term.recovering.float())
    return weight * cost.clamp(max=4.) + (1.-weight) * posture_math.orientation_cost(gravity, term.command)
