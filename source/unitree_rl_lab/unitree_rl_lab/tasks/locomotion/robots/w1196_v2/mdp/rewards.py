from __future__ import annotations
import torch
from typing import TYPE_CHECKING
from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_apply
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from .gait import gait_motion_weight, get_phase
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ActionAccelerationPenalty(ManagerTermBase):
    """Original second action difference, with per-environment reset support."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_previous = env.action_manager.prev_action.clone()

    def reset(self, env_ids=None):
        if env_ids is None:
            self.previous_previous.zero_()
        else:
            self.previous_previous[env_ids] = 0

    def __call__(self, env):
        previous = env.action_manager.prev_action
        acceleration = torch.clamp(
            env.action_manager.action - 2.0 * previous + self.previous_previous, -2.0, 2.0
        )
        self.previous_previous.copy_(previous)
        return acceleration.square().sum(dim=1)

def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), std: float = 0.5,
    std_y: float | None = None, std_backward: float | None = None,
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command("base_velocity")
    error_sq = torch.square(cmd[:, :2] - asset.data.root_lin_vel_b[:, :2])
    if std_backward is not None:
        # At zero longitudinal command, constrain drift as tightly as during reverse walking.
        variance_x = torch.where(cmd[:, 0] > 0., std**2, std_backward**2)
        lateral_std = std if std_y is None else std_y
        return torch.exp(-(error_sq[:, 0] / variance_x + error_sq[:, 1] / lateral_std**2))
    if std_y is None:
        return torch.exp(-error_sq.sum(dim=1) / std**2)
    return torch.exp(-(error_sq[:, 0] / std**2 + error_sq[:, 1] / std_y**2))

def track_ang_vel_z_exp(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command("base_velocity")
    ang_vel_error = torch.square(cmd[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-4 * ang_vel_error)

def is_alive(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (~env.termination_manager.terminated).float()

def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])

def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)

def joint_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)

def joint_acc_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)

def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    diff = torch.clamp(env.action_manager.action - env.action_manager.prev_action, -1.0, 1.0)
    return torch.sum(torch.square(diff), dim=1)

def joint_pos_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    out_of_limits = -(
            asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    ).clip(max=0.0)
    out_of_limits += (
            asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    ).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)

def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)

def ankle_action(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """惩罚踝关节的动作量，让踝被动、脚触地时自然贴合（移植自 TienKung）。"""
    return torch.sum(torch.abs(env.action_manager.action[:, asset_cfg.joint_ids]), dim=1)

def ankle_torque(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """惩罚踝关节输出力矩，使踝柔顺、不主动扭地面（移植自 TienKung）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1)

def joint_deviation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(angle), dim=1)

def feet_x_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    leftfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.root_link_pos_w[:, :]
    rightfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :] - asset.data.root_link_pos_w[:, :]
    leftfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), rightfoot)
    x_distance_b = torch.abs(leftfoot_b[:, 0] - rightfoot_b[:, 0])
    x_vel_flag = torch.abs(env.command_manager.get_command("base_velocity")[:, 0]) < 0.1
    return x_distance_b * x_vel_flag

def feet_y_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, threshold: float = 0.36) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    leftfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.root_link_pos_w[:, :]
    rightfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :] - asset.data.root_link_pos_w[:, :]
    leftfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), rightfoot)
    y_distance_b = torch.abs(torch.abs(leftfoot_b[:, 1] - rightfoot_b[:, 1]) - threshold)
    y_vel_flag = torch.abs(env.command_manager.get_command("base_velocity")[:, 1]) < 0.1
    return y_distance_b * y_vel_flag

def flat_orientation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)

def _get_leg_phases(env: ManagerBasedRLEnv):
    cycle_phase = get_phase(env)
    off_tensor = torch.tensor(env.cfg.gait.feet_offset, device=env.device).unsqueeze(0)
    leg_phases = (cycle_phase + off_tensor) % 1.0
    return leg_phases

def feet_gait(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, moving_only: bool = False, command_threshold: float = 0.1,
    stop_transition_time: float = 0.0,
) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    leg_phases = _get_leg_phases(env)
    should_be_stance = leg_phases < env.cfg.gait.stance_ratio
    match = (should_be_stance == is_contact)
    reward = torch.mean(torch.where(match, 1.0, -0.5), dim=1)
    if moving_only:  # 速度开关: 零速命令时不奖励踏步(用于静止站立任务)
        reward = reward * gait_motion_weight(env, command_threshold, stop_transition_time)
    return reward

def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward

def feet_clearance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float = 0.1, moving_only: bool = False, sensor_cfg: SceneEntityCfg | None = None, command_threshold: float = 0.1, foot_height_offset: float = 0.0135, stop_transition_time: float = 0.0) -> torch.Tensor:
    """Reward swing clearance using the foot body's nominal origin-to-sole height."""
    asset = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    feet_pos_z = feet_pos[:, :, 2] - foot_height_offset
    if sensor_cfg is not None:
        # 地形相对化: 每只脚取 height_scanner 中水平距离最近的命中点作为脚下地面高度(rough 用)
        ray_hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w  # (N, R, 3), 未命中为 inf
        dist = torch.cdist(feet_pos[:, :, :2], ray_hits[:, :, :2])  # (N, feet, R), inf 命中点不会被选中
        ground_z = torch.gather(ray_hits[:, :, 2], 1, dist.argmin(dim=-1))
        feet_pos_z = feet_pos_z - torch.nan_to_num(ground_z, nan=0.0, posinf=0.0, neginf=0.0)
    leg_phases = _get_leg_phases(env)
    swing_duration = 1.0 - env.cfg.gait.stance_ratio
    in_swing = leg_phases > env.cfg.gait.stance_ratio
    swing_progress = torch.zeros_like(leg_phases)
    swing_progress[in_swing] = (leg_phases[in_swing] - env.cfg.gait.stance_ratio) / swing_duration
    weight = torch.sin(swing_progress * torch.pi) ** 2
    shortfall = torch.clamp(target_height - feet_pos_z, min=0.0)
    error = weight * shortfall ** 2
    reward = torch.exp(-error / 0.005).mean(dim=1)
    if moving_only:  # 速度开关: 零速命令时不奖励抬脚(用于静止站立任务)
        reward = reward * gait_motion_weight(env, command_threshold, stop_transition_time)
    return reward

def contact_forces(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    violation = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] - threshold
    return torch.sum(violation.clip(min=0.0), dim=1)

def feet_flat(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pitch_scale: float = 0.1,
) -> torch.Tensor:
    """罚脚底板偏离水平：把重力方向转到脚坐标系，其水平分量即 sin(倾角)。

    pitch_scale 单独缩放俯仰项，因为俯仰受踝 pitch ±0.4rad 限位制约（支撑末期存在
    降不到 0 的运动学地板值），默认 0.1 只做弱约束；需要强调脚掌全程水平时上调。
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    gravity_dir_w = torch.tensor([0.0, 0.0, -1.0], device=env.device)
    gravity_dir_w = gravity_dir_w.repeat(env.num_envs, 2, 1)
    gravity_b = quat_apply_inverse(foot_quat, gravity_dir_w)
    roll_error = torch.square(gravity_b[:, :, 1])
    pitch_error = torch.square(gravity_b[:, :, 0])
    return torch.sum(roll_error + pitch_scale * pitch_error, dim=1)

def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward
