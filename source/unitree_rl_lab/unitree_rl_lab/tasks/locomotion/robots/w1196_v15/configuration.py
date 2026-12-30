"""Standing and reactive balance expert with the V8 hardware observation/action ABI."""
import math

import torch
from isaaclab.managers import EventTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from ..w1196_v8.agents import W1196V8PPORunnerCfg
from ..w1196_v8.body_env_cfg import W1196V8EnvCfg
from ..w1196_v14.configuration import support_error
from ..w1196_v14.disturbances import HorizontalPerturbation, recovery_end, relaxation, reset_recovery
from ..w1196_yaw.runtime import randomize_friction
from .recovery_step import RecoveryLanding
from .recovery_stance import recovered_stance_width


def difficulty(env):
    # Twenty-four policy steps per PPO iteration. Keep weak examples at full difficulty.
    return min(1., .35 + .65 * env.common_step_counter / (24 * 500))


def reset_standing_recovery(env, env_ids):
    reset_recovery(env, env_ids)
    if not hasattr(env, '_v15_disturbance_release_tick'):
        env._v15_disturbance_release_tick = torch.full_like(env.episode_length_buf, -1)
    env._v15_disturbance_release_tick[slice(None) if env_ids is None else env_ids] = -1


class StandingPerturbation(HorizontalPerturbation):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        # Fixed quiet cohort keeps long undisturbed episodes in the batch at every difficulty.
        self.next_start[::5] = torch.iinfo(torch.long).max

    def __call__(self, env, env_ids, interval_s, duration_s, weight_fraction, anchor_displacement_m,
                 long_probability, long_duration_s, long_weight_fraction, strong_standing_probability,
                 strong_standing_weight_fraction):
        scale = difficulty(env)
        def scaled(bounds):
            return tuple(value * scale for value in bounds)
        super().__call__(env, env_ids, interval_s, duration_s, scaled(weight_fraction), scaled(anchor_displacement_m),
                         long_probability, long_duration_s, scaled(long_weight_fraction), strong_standing_probability,
                         scaled(strong_standing_weight_fraction))
        # The event manager runs after reward computation. A force starting at tick t
        # affects the subsequent physics steps up to and including reward tick t + length.
        release = env._v15_disturbance_release_tick
        starts = self.start == env.common_step_counter
        torch.maximum(release, torch.where(starts, self.start + self.length, -1), out=release)


def velocity_increment(env, env_ids, max_speed):
    """Add isotropic delta-v in the horizontal plane; preserve existing vertical/angular velocity."""
    ids = env_ids[env_ids % 5 != 0]
    robot = env.scene['robot']
    delta = torch.empty(len(ids), 2, device=env.device).uniform_(0., 1.)
    angle = 2. * math.pi * delta[:, 0]
    speed = delta[:, 1] * max_speed * difficulty(env)
    velocity = robot.data.root_com_vel_w[ids].clone()
    velocity[:, :2] += torch.stack((angle.cos(), angle.sin()), dim=1) * speed[:, None]
    robot.write_root_velocity_to_sim(velocity, env_ids=ids)
    release = env._v15_disturbance_release_tick
    release[ids] = release[ids].clamp_min(env.common_step_counter)
    end = recovery_end(env)
    end[ids] = torch.maximum(end[ids], env.episode_length_buf[ids] + round(.75 / env.step_dt))


def quiet_pose(env):
    data = env.scene['robot'].data
    return (1. - relaxation(env)) * (data.joint_pos - data.default_joint_pos).abs().mean(1)


def quiet_support(env, sensor_cfg):
    load = env.scene[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    return (1. - relaxation(env)) * (load > 5.).all(1).float()


def quiet_motion(env):
    data = env.scene['robot'].data
    speed = data.root_com_lin_vel_w[:, :2].square().sum(1)
    yaw = data.root_ang_vel_b[:, 2].square()
    return (1. - relaxation(env)) * torch.exp(-speed / .08**2 - yaw / .25**2)


def upright(env):
    gravity = env.scene['robot'].data.projected_gravity_b
    return torch.exp(-(gravity[:, :2].square().sum(1)) / math.sin(math.radians(15))**2)


def fell(env):
    return env.termination_manager.terminated.float()


@configclass
class W1196V15EnvCfg(W1196V8EnvCfg):
    handoff_bank: str = ''
    handoff_fraction: float = .20

    def __post_init__(self):
        super().__post_init__()
        terrain = self.scene.terrain.terrain_generator
        flat = terrain.sub_terrains['flat'].copy()
        flat.proportion = 1.
        terrain.sub_terrains = {'flat': flat}
        command = self.commands.base_velocity
        command.rel_standing_envs = 1.
        for ranges in (command.ranges, command.limit_ranges):
            ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0., 0.)
        self.curriculum.lin_vel_cmd_levels = self.curriculum.ang_vel_cmd_levels = None
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase.params.update(gate_by_cmd=True, command_threshold=.05, stop_transition_time=0.)
        events = self.events
        events.reset_base.params['pose_range'] = {'yaw': (-math.pi, math.pi)}
        events.reset_base.params['velocity_range'] = {}
        events.reset_robot_joints.params.update(position_range=(-.012, .012), velocity_range=(-.04, .04))
        events.reset_recovery = EventTermCfg(func=reset_standing_recovery, mode='reset')
        events.joint_friction = EventTermCfg(func=randomize_friction, mode='reset', params={'scale_range': (.8, 1.2)})
        dt = self.sim.dt * self.decimation
        events.horizontal_perturbation = EventTermCfg(func=StandingPerturbation, mode='interval',
            interval_range_s=(dt, dt), is_global_time=True, params=dict(interval_s=(3.5, 6.), duration_s=(.15, .4),
            weight_fraction=(.04, .24), anchor_displacement_m=(.03, .15), long_probability=.55,
            long_duration_s=(.45, .95), long_weight_fraction=(.06, .23), strong_standing_probability=.45,
            strong_standing_weight_fraction=(.24, .36)))
        events.push_robot = EventTermCfg(func=velocity_increment, mode='interval', interval_range_s=(5., 8.),
                                        params={'max_speed': .55})
        rewards = self.rewards
        sensor = rewards.gait.params['sensor_cfg'].copy()
        feet = rewards.feet_x_distance.params['asset_cfg'].copy()
        for name in ('track_lin_vel_xy', 'track_ang_vel_z', 'base_yaw', 'gait', 'feet_clearance',
                     'feet_y_distance', 'feet_x_distance', 'joint_deviation_legs', 'joint_deviation_hip_yaw',
                     'ankle_action', 'ankle_torque', 'flat_orientation', 'feet_flat'):
            setattr(rewards, name, None)
        rewards.alive.weight = 1.
        rewards.base_angular.weight = -.035
        rewards.action_rate.weight = -.015
        rewards.action_acc.weight = -.004
        rewards.joint_vel.weight = -.00025
        rewards.quiet_pose = RewardTermCfg(func=quiet_pose, weight=-4.)
        rewards.quiet_support = RewardTermCfg(func=quiet_support, weight=.4, params={'sensor_cfg': sensor.copy()})
        rewards.quiet_motion = RewardTermCfg(func=quiet_motion, weight=.8)
        rewards.upright = RewardTermCfg(func=upright, weight=1.5)
        rewards.capture = RewardTermCfg(func=support_error, weight=-1.5, params={'sensor_cfg': sensor, 'asset_cfg': feet})
        rewards.recovery_landing = RewardTermCfg(func=RecoveryLanding, weight=.5,
            params={'asset_cfg': feet.copy(), 'sensor_cfg': sensor.copy()})
        rewards.recovered_stance_width = RewardTermCfg(func=recovered_stance_width, weight=.6,
            params={'asset_cfg': feet.copy(), 'sensor_cfg': sensor.copy()})
        rewards.fall = RewardTermCfg(func=fell, weight=-50.)  # Per-second manager weight, -1 for each fall.


@configclass
class W1196V15RunnerCfg(W1196V8PPORunnerCfg):
    experiment_name = 'w1196_v15_stand'
    run_name = 'paired_stand_actor76600'

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = .04
        self.algorithm.learning_rate = .00008
        self.algorithm.schedule = 'fixed'
        self.algorithm.entropy_coef = .001
