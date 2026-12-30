"""Task routing and bounded, terrain-relative standing rewards. No actuator changes."""
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs import mdp as core
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, wrap_to_pi
from ..w1196_v2 import mdp as old
from ..w1196_v2.mdp.gait import gait_motion_weight, get_phase


def course_mask(env):
    terrain = env.scene.terrain
    # Terrain columns are assigned deterministically: first 50% flat, remaining ridge.
    return terrain.terrain_types >= terrain.cfg.terrain_generator.num_cols // 2


class FlatStartVelocityCommand(UniformVelocityCommand):
    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["action_clip_fraction"] = (self._env.action_manager.action.abs() >= 4.999).float().mean(1)
        self.metrics["stand_longest_s"] = getattr(self._env, "_stand_longest", torch.zeros(self.num_envs,device=self.device)).clone()
        delta = self.robot.data.root_pos_w[:,0] - self._env.scene.terrain.env_origins[:,0]
        self.metrics["course_progress_m"] = delta.abs() * course_mask(self._env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        course = course_mask(self._env)[ids]
        # Flat 1/2: half always stand, half mixed walk / stop / turn / lateral.
        always_stand = (~course) & ((ids % 2) == 0)
        self.is_standing_env[ids] |= always_stand
        self.is_standing_env[ids[course]] = False
        progress = min(1.0, self._env.common_step_counter / (6000 * 24))
        self.vel_command_b[ids] *= 0.4 + 0.6 * progress
        mixed_ids = ids[(~course) & ~always_stand]
        # Explicit pure forward/backward, lateral and yaw samples, plus combined commands.
        mode = torch.randint(0, 4, (len(mixed_ids),), device=self.device)
        for axis in range(3):
            self.vel_command_b[mixed_ids[(mode != 0) & (mode != axis+1)], axis] = 0.
        ci = ids[course]
        if ci.numel():
            self.vel_command_b[ci, 0] = torch.empty(len(ci), device=self.device).uniform_(0.20, 0.30 + 0.15*progress)
            self.vel_command_b[ci, 1:] = 0.
            self.time_left[ci] = 30.0
            self.heading_target[ci] = getattr(self._env, "_course_heading", self.robot.data.heading_w)[ci]
        # CommandManager reset resamples before the first observation, without _update_command.
        self.vel_command_b[ids[self.is_standing_env[ids]]] = 0.

    def _update_command(self):
        super()._update_command()
        ids = course_mask(self._env).nonzero(as_tuple=False).flatten()
        # Do not request stops on the ramp in this experiment. Later slope-standing is separate.
        self.is_standing_env[ids] = False
        self.vel_command_b[ids, 2] = (1.5 * wrap_to_pi(self.heading_target[ids] - self.robot.data.heading_w[ids])).clamp(-0.6, 0.6)
        # Consecutive physical stillness, not reward or survival, admits the ramp curriculum.
        if not hasattr(self._env, "_stand_streak"):
            self._env._stand_streak = torch.zeros(self.num_envs, device=self.device)
            self._env._stand_longest = torch.zeros_like(self._env._stand_streak)
        robot = self.robot.data
        if not hasattr(self, "_stand_foot_ids"):
            self._stand_foot_ids = self.robot.find_bodies(["Link_R6", "Link_L6"])[0]
            self._stand_contact_ids = self._env.scene["contact_forces"].find_bodies(["Link_R6", "Link_L6"])[0]
        support_height = robot.root_pos_w[:,2] - robot.body_pos_w[:,self._stand_foot_ids,2].mean(1) + .015
        contact = self._env.scene["contact_forces"].data
        feet_supported = ((contact.current_contact_time[:,self._stand_contact_ids] > .08)
                          & (contact.net_forces_w[:,self._stand_contact_ids].norm(dim=-1) > 5.)).all(1)
        quiet = ((self.command.norm(dim=1) < 1e-6)
                 & (robot.root_lin_vel_b.norm(dim=1) < .08)
                 & (robot.root_ang_vel_b.norm(dim=1) < .25)
                 & (robot.joint_vel.square().mean(1).sqrt() < .5)
                 & (robot.projected_gravity_b[:,2] < -.98)
                 & (support_height > .48) & (support_height < .56) & feet_supported)
        self._env._stand_streak = torch.where(quiet, self._env._stand_streak + self._env.step_dt, 0.)
        self._env._stand_longest = torch.maximum(self._env._stand_longest, self._env._stand_streak)


@configclass
class FlatStartVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type = FlatStartVelocityCommand


def reset_flat_start(env, env_ids):
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    robot = env.scene["robot"]
    state = robot.data.default_root_state[ids].clone()
    state[:, :3] += env.scene.env_origins[ids]
    state[:, :2] += torch.empty((len(ids), 2), device=env.device).uniform_(-0.12, 0.12)
    course = course_mask(env)[ids]
    yaw = torch.empty(len(ids), device=env.device).uniform_(-torch.pi, torch.pi)
    direction = torch.randint(0, 2, (len(ids),), device=env.device) * torch.pi
    yaw[course] = direction[course] + torch.empty(int(course.sum()), device=env.device).uniform_(-0.05, 0.05)
    zeros = torch.zeros_like(yaw)
    state[:, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)
    state[:, 7:13] = torch.empty((len(ids), 6), device=env.device).uniform_(-0.03, 0.03)
    if not hasattr(env, "_course_heading"):
        env._course_heading = torch.zeros(env.num_envs, device=env.device)
    env._course_heading[ids] = direction
    if hasattr(env, "_stand_streak"):
        env._stand_streak[ids] = 0.
        env._stand_longest[ids] = 0.
    robot.write_root_pose_to_sim(state[:, :7], env_ids=ids)
    robot.write_root_velocity_to_sim(state[:, 7:13], env_ids=ids)


def reset_joints_gentle(env, env_ids):
    progress = min(1., env.common_step_counter / (8000 * 24))
    amount = 0.02 + 0.06 * progress
    core.reset_joints_by_offset(env, env_ids, position_range=(-amount, amount), velocity_range=(-0.1, 0.1))


def delayed_push(env, env_ids):
    # Preserve passive actuator dynamics. Delay external disturbance until basic balance exists.
    progress = min(1., max(0., (env.common_step_counter / 24 - 8000) / 8000))
    if progress > 0:
        core.push_by_setting_velocity(env, env_ids, velocity_range={"x": (-0.2*progress, 0.2*progress), "y": (-0.2*progress, 0.2*progress)})


def terrain_curriculum(env, env_ids):
    terrain = env.scene.terrain
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    delta = env.scene["robot"].data.root_pos_w[ids, :2] - terrain.env_origins[ids, :2]
    course = course_mask(env)[ids]
    success = (delta[:, 0].abs() >= 4.35) & (delta[:, 1].abs() < 1.5) & ~env.termination_manager.terminated[ids]
    failed = env.termination_manager.terminated[ids]
    all_ids = torch.arange(env.num_envs, device=env.device)
    permanent_stand = (~course_mask(env)) & ((all_ids % 2) == 0)
    if not hasattr(env, "_stand_recent_pass"):
        env._stand_recent_pass = torch.zeros(env.num_envs,device=env.device)
    if hasattr(env, "_stand_longest"):
        stand_ids = ids[permanent_stand[ids]]
        env._stand_recent_pass[stand_ids] = ((env._stand_longest[stand_ids] >= 3.) & ~env.termination_manager.terminated[stand_ids]).float()
    stand_pass = env._stand_recent_pass[permanent_stand].mean()
    # Flat-only first 2000 updates; at most one new slope level per 2000 further updates.
    cap = min(9, max(0, int(env.common_step_counter // (2000*24))))
    levels = terrain.terrain_levels[ids] + (success & course & (stand_pass >= .6)).long() - (failed & course).long()
    terrain.terrain_levels[ids] = torch.where(course, levels.clamp(0, cap), 0)
    terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
    attempts = course.sum().clamp(min=1)
    return {"level": terrain.terrain_levels.float().mean(), "allowed_level": float(cap),
            "course_success": (success & course).sum()/attempts,
            "course_attempts": course.sum(), "course_completed": (success & course).sum(),
            "stand_3s_pass_fraction": stand_pass}


def course_complete(env):
    delta = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.terrain.env_origins[:, :2]
    return course_mask(env) & (delta[:, 0].abs() >= 4.4) & (delta[:, 1].abs() < 1.5)


def tile_boundary(env):
    delta = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.terrain.env_origins[:, :2]
    return (delta[:, 0].abs() > 5.8) | (delta[:, 1].abs() > 3.4)


def continuous_phase(env):
    # Update transition bookkeeping but never shrink the actor's sin/cos unit circle.
    gait_motion_weight(env, 1e-6, 0.6, update_state=True)
    phase = get_phase(env).squeeze(1) * 2 * torch.pi
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=1)


def tracking_xy(env):
    error = env.command_manager.get_command("base_velocity")[:, :2] - env.scene["robot"].data.root_lin_vel_b[:, :2]
    return torch.exp(-error.square().sum(1) / 0.15**2)


def tracking_yaw(env):
    error = env.command_manager.get_command("base_velocity")[:, 2] - env.scene["robot"].data.root_ang_vel_b[:, 2]
    return torch.exp(-error.square() / 0.35**2)


def foot_ground(env, asset_cfg):
    feet = env.scene["robot"].data.body_pos_w[:, asset_cfg.body_ids]
    hits = env.scene["height_scanner"].data.ray_hits_w
    nearest = torch.cdist(feet[:, :, :2], hits[:, :, :2]).argmin(-1)
    return feet, torch.nan_to_num(hits[:, :, 2].gather(1, nearest), nan=0., posinf=0., neginf=0.)


def posture_quality(env, asset_cfg):
    _, ground = foot_ground(env, asset_cfg)
    height = env.scene["robot"].data.root_pos_w[:, 2] - ground.mean(1)
    height_q = torch.exp(-((height - 0.51722) / 0.07).square())
    upright = torch.exp(-env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(1) / 0.2**2)
    return height_q * upright


def standing_quality(env, asset_cfg, sensor_cfg):
    robot = env.scene["robot"]
    sensor = env.scene[sensor_cfg.name]
    contact = (sensor.data.net_forces_w[:, sensor_cfg.body_ids].norm(dim=-1) > 5.) & (sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.08)
    still = torch.exp(-robot.data.root_lin_vel_b.square().sum(1)/0.08**2 - robot.data.root_ang_vel_b.square().sum(1)/0.25**2 - robot.data.joint_vel.square().mean(1)/0.6**2)
    weight = 1. - gait_motion_weight(env, 1e-6, 0.6)
    return weight * posture_quality(env, asset_cfg) * contact.all(1) * still


def gated_gait(env, asset_cfg, sensor_cfg):
    motion = gait_motion_weight(env, 1e-6, 0.6)
    return old.feet_gait(env, sensor_cfg) * motion * posture_quality(env, asset_cfg)


def swing_clearance(env, asset_cfg):
    feet, ground = foot_ground(env, asset_cfg)
    phases = (get_phase(env) + torch.tensor(env.cfg.gait.feet_offset, device=env.device)[None]) % 1.
    progress = ((phases - env.cfg.gait.stance_ratio)/(1.-env.cfg.gait.stance_ratio)).clamp(0., 1.)
    swing = phases > env.cfg.gait.stance_ratio
    target = 0.06 * torch.sin(torch.pi*progress)
    error = feet[:, :, 2] - 0.015 - ground - target
    score = (torch.exp(-error.square()/0.025**2) * swing).sum(1) / swing.sum(1).clamp(min=1)
    return score * gait_motion_weight(env, 1e-6, 0.6) * posture_quality(env, asset_cfg)


def action_size(env):
    return env.action_manager.action.square().mean(1)
