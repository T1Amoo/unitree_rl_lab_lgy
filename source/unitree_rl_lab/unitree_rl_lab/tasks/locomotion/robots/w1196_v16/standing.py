"""Phase-free low-speed tracking, settling and disturbance response."""
import math

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul, yaw_quat

from ..w1196_v14.disturbances import relaxation


def zero_phase(env, constant_zero=True):
    if not constant_zero:
        raise ValueError('V16 requires two constant-zero phase channels')
    return env.scene['robot'].data.joint_pos.new_zeros((env.num_envs, 2))


def early_termination(env):
    """One event per failed episode before its time limit, even if multiple failure terms fire."""
    manager = env.termination_manager
    return (manager.terminated & ~manager.time_outs).float()


def reset_generic_base(env, env_ids, moving_fraction, speed_range):
    """Start near the neutral configuration, occasionally with independent live momentum."""
    robot = env.scene['robot']
    root = robot.data.default_root_state[env_ids].clone()
    sample = torch.rand(len(env_ids), 7, device=env.device)
    dynamic = sample[:, 0] < moving_fraction
    angle_limit = torch.where(dynamic, .07, .015)
    roll, pitch = (sample[:, 1:3] * 2. - 1.).T * angle_limit
    yaw = (sample[:, 3] * 2. - 1.) * math.pi
    root[:, :3] += env.scene.env_origins[env_ids]
    root[:, 3:7] = quat_mul(root[:, 3:7], quat_from_euler_xyz(roll, pitch, yaw))
    heading = 2. * math.pi * sample[:, 4]
    speed = dynamic * (speed_range[0] + (speed_range[1] - speed_range[0]) * sample[:, 5])
    root[:, 7:9] += torch.stack((heading.cos(), heading.sin()), dim=1) * speed[:, None]
    root[:, 12] += dynamic * (.6 * sample[:, 6] - .3)
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)


def is_standing(env):
    return (env.command_manager.get_command('base_velocity') == 0.).all(1)


def quiet_weight(env, stop_buffer_s, ramp_s):
    cmd = env.command_manager.get_term('base_velocity')
    age_steps = env.common_step_counter - cmd.standing_since
    # A zero command sampled at reset starts at full weight. A later move-to-zero
    # transition first allows braking, then smoothly restores the posture reward.
    phase = ((age_steps * env.step_dt - stop_buffer_s) / ramp_s).clamp(0., 1.)
    stop_weight = torch.where(age_steps >= env.episode_length_buf, 1., phase * (3. - 2. * phase))
    return cmd.is_standing_env * stop_weight * (1. - relaxation(env))


def quiet_default_target(env, width_deg, stop_buffer_s, ramp_s):
    """Score the model-space target already submitted to the actuators this control step."""
    data = env.scene['robot'].data
    mse = (data.joint_pos_target - data.default_joint_pos).square().mean(dim=1)
    return quiet_weight(env, stop_buffer_s, ramp_s) / (1. + mse / math.radians(width_deg)**2)


def tracking_xy(env, std_forward, std_backward, std_y):
    cmd = env.command_manager.get_command('base_velocity')
    err = env.scene['robot'].data.root_lin_vel_b[:, :2] - cmd[:, :2]
    # Without a longitudinal command, retain the symmetric V14 drift tolerance.
    std_x = torch.where(cmd[:, 0] > 0., std_forward, std_backward)
    return torch.exp(-((err[:, 0] / std_x).square() + (err[:, 1] / std_y).square()))


def tracking_yaw(env, std):
    cmd = env.command_manager.get_command('base_velocity')
    err = env.scene['robot'].data.root_ang_vel_b[:, 2] - cmd[:, 2]
    return torch.exp(-err.square() / std**2)


def tracking_xy_yaw_frame(env, std_forward, std_backward, std_y):
    """Score planar speed in the heading frame, independent of body pitch or roll."""
    cmd = env.command_manager.get_command('base_velocity')
    data = env.scene['robot'].data
    velocity = quat_apply_inverse(yaw_quat(data.root_quat_w), data.root_lin_vel_w)
    error = velocity[:, :2] - cmd[:, :2]
    std_x = torch.where(cmd[:, 0] > 0., std_forward, std_backward)
    return torch.exp(-((error[:, 0] / std_x).square() + (error[:, 1] / std_y).square()))


class ForwardWindowTracking(ManagerTermBase):
    """Score steady straight-ahead motion using mean lateral velocity over 0.6 seconds."""
    window_s = .6

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.frames = max(1, round(self.window_s / env.step_dt))
        self.lateral = torch.zeros((self.frames, env.num_envs), device=env.device)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.previous_x = torch.zeros(env.num_envs, device=env.device)
        self.index = 0

    def reset(self, env_ids=None):
        # Old slots are all overwritten before a full window can be used again.
        self.count[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env, std_forward, std_backward, std_y):
        cmd = env.command_manager.get_command("base_velocity")
        data = env.scene["robot"].data
        velocity = quat_apply_inverse(yaw_quat(data.root_quat_w), data.root_lin_vel_w)
        pure_forward = (cmd[:, 0] > 0.) & (cmd[:, 1] == 0.) & (cmd[:, 2] == 0.)
        continuing = pure_forward & (self.previous_x == cmd[:, 0])
        self.count = torch.where(continuing, (self.count + 1).clamp_max(self.frames), pure_forward.long())
        self.previous_x.copy_(cmd[:, 0])
        self.lateral[self.index].copy_(velocity[:, 1])
        self.index = (self.index + 1) % self.frames
        lateral = torch.where(self.count == self.frames, self.lateral.mean(0), velocity[:, 1])
        std_x = torch.where(cmd[:, 0] > 0., std_forward, std_backward)
        return torch.exp(-((velocity[:, 0] - cmd[:, 0]) / std_x).square()
                         - ((lateral - cmd[:, 1]) / std_y).square())


def tracking_yaw_world(env, std):
    """Score the angular velocity around the vertical world axis."""
    cmd = env.command_manager.get_command('base_velocity')
    error = env.scene['robot'].data.root_ang_vel_w[:, 2] - cmd[:, 2]
    return torch.exp(-(error / std).square())


def biped_air_time(env, sensor_cfg, threshold, command_fraction=None, recovered_only=False, exclude_forward=False, exclude_exchange=False):
    """LeggedLab G1 single-contact time, including turns in its command gate."""
    data = env.scene.sensors[sensor_cfg.name].data
    contact_time = data.current_contact_time[:, sensor_cfg.body_ids]
    air_time = data.current_air_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.
    shorter_duration = torch.where(in_contact, contact_time, air_time).amin(dim=1)
    cmd = env.command_manager.get_command('base_velocity')
    if command_fraction is None:
        moving = cmd[:, :2].norm(dim=1) + cmd[:, 2].abs() > .1
    else:
        ranges = env.cfg.commands.base_velocity.ranges
        vx = cmd[:, 0] / torch.where(cmd[:, 0] < 0, abs(ranges.lin_vel_x[0]), ranges.lin_vel_x[1])
        vy = cmd[:, 1] / ranges.lin_vel_y[1]
        turn = cmd[:, 2].abs() / ranges.ang_vel_z[1]
        moving = torch.maximum(torch.sqrt(vx.square() + vy.square()), turn) > command_fraction
    if exclude_forward:
        from .two_step import near_forward
        moving = moving & ~near_forward(cmd)
    if exclude_exchange:
        from .two_step import exchange_axis
        moving = moving & (exchange_axis(cmd) == 0)
    if recovered_only:
        moving = moving & (relaxation(env) <= 0.)
    return shorter_duration.clamp(max=threshold) * (in_contact.sum(dim=1) == 1) * moving


def feet_in_flight(env, sensor_cfg, threshold):
    """Return one when both feet stayed below the force threshold over the contact history."""
    data = env.scene.sensors[sensor_cfg.name].data
    forces = data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    return ~(forces.norm(dim=-1).amax(dim=1) > threshold).any(dim=1)


def settling_weight(env):
    data = env.scene['robot'].data
    # A real moving-to-zero switch can need one more step. Once the short
    # transition has passed, tilt/velocity alone cannot switch off quiet terms.
    elapsed = env.command_manager.get_term('base_velocity').standing_age()
    initial = env.episode_length_buf * env.step_dt
    settle = (torch.minimum(elapsed, initial) / .50).clamp(0., 1.)
    speed = data.root_com_lin_vel_w[:, :2].norm(dim=1)
    tilt = data.projected_gravity_b[:, :2].norm(dim=1)
    risk = torch.maximum((speed - .06) / .18, (tilt - .05) / .13).clamp(0., 1.)
    relief = relaxation(env) * (.25 + .75 * risk)
    return is_standing(env) * settle * (1. - relief)


def quiet_pose(env):
    data = env.scene['robot'].data
    return settling_weight(env) * (data.joint_pos - data.default_joint_pos).abs().mean(1)


def quiet_motion(env):
    data = env.scene['robot'].data
    speed = data.root_com_lin_vel_w[:, :2].square().sum(1)
    yaw = data.root_ang_vel_b[:, 2].square()
    return settling_weight(env) * torch.exp(-speed / .07**2 - yaw / .18**2)


def quiet_support(env, sensor_cfg):
    load = env.scene[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0.)
    balanced = (load.min(1).values > .16 * load.sum(1)) & (load > 5.).all(1)
    return settling_weight(env) * balanced


def crossing_cost(env, asset_cfg, minimum_m):
    data = env.scene[asset_cfg.name].data
    feet = data.body_link_pos_w[:, asset_cfg.body_ids, :2]  # right, left
    span = feet[:, 1] - feet[:, 0]
    heading = data.heading_w
    signed_width = span[:, 1] * heading.cos() - span[:, 0] * heading.sin()
    return ((minimum_m - signed_width) / minimum_m).clamp(0., 2.).square()
