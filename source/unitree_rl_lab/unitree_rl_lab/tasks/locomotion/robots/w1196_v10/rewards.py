"""Phase-aware posture rewards; no actuator or observation modifications."""
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from . import reward_math as math
from ..w1196_v2.mdp.gait import get_phase


def phases(env):
    return (get_phase(env) + torch.tensor(env.cfg.gait.feet_offset, device=env.device)) % 1.


def command(env):
    return env.command_manager.get_command('base_velocity')


def velocity_yaw_frame(env):
    robot = env.scene['robot']
    linear = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), robot.data.root_lin_vel_w)
    return torch.cat((linear[:, :2], robot.data.root_ang_vel_w[:, 2:3]), -1)


def foot_geometry(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    q = robot.data.body_quat_w[:, asset_cfg.body_ids]
    forward = torch.zeros_like(robot.data.body_pos_w[:, asset_cfg.body_ids]); forward[..., 0] = 1.
    forward_w = quat_apply(q, forward)
    heading = yaw_quat(robot.data.root_quat_w)[:, None].expand(-1, 2, -1)
    forward_b = quat_apply_inverse(heading, forward_w)
    relative = robot.data.body_pos_w[:, asset_cfg.body_ids] - robot.data.root_link_pos_w[:, None]
    pos_b = quat_apply_inverse(heading, relative)
    yaw = torch.atan2(forward_b[..., 1], forward_b[..., 0])
    gap = math.footprint_gap(pos_b[..., :2], forward_b[..., :2])
    return yaw, gap, pos_b[:, 1, 1] - pos_b[:, 0, 1]


def track_linear(env):
    error = velocity_yaw_frame(env)[:, :2] - command(env)[:, :2]
    return torch.exp(-error.square().sum(-1) / .25**2)


def track_yaw(env):
    return torch.exp(-((velocity_yaw_frame(env)[:, 2] - command(env)[:, 2]) / .5).square())


def vertical_velocity(env):
    return env.scene['robot'].data.root_lin_vel_w[:, 2].square()


def posture(env):
    return math.posture_cost(env.scene['robot'].data.projected_gravity_b, command(env))


def height(env):
    # V10 admits only zero-height flat terrain tiles; the tiled origin is not
    # inferred from the robot's feet (which would reward lifting both feet).
    return math.height_cost(env.scene['robot'].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])


def foot_heading(env, asset_cfg):
    return math.foot_yaw_cost(foot_geometry(env, asset_cfg)[0], command(env))


def foot_gap(env, asset_cfg):
    _, gap, width = foot_geometry(env, asset_cfg)
    return math.foot_gap_cost(gap, width)


def foot_width(env, asset_cfg):
    return math.width_cost(foot_geometry(env, asset_cfg)[2])


def stance_knee(env, asset_cfg):
    knees = env.scene['robot'].data.joint_pos[:, asset_cfg.joint_ids]
    return math.stance_knee_cost(knees, (phases(env) < env.cfg.gait.stance_ratio).float())


def clearance(env, asset_cfg):
    h = env.scene['robot'].data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, None, 2] - .015
    return math.clearance_reward(h, phases(env), command(env), env.cfg.gait.stance_ratio)


def stance_foot_flat(env, asset_cfg):
    robot = env.scene['robot'];q = robot.data.body_quat_w[:, asset_cfg.body_ids]
    gravity = torch.zeros_like(robot.data.body_pos_w[:, asset_cfg.body_ids]);gravity[..., 2] = -1.
    g = quat_apply_inverse(q, gravity)
    cost = g[..., 1].square() + .1 * g[..., 0].square()
    return (cost * (phases(env) < env.cfg.gait.stance_ratio)).sum(-1)
