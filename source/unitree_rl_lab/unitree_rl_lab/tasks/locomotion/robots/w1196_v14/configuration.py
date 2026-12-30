"""V8 walking rewards and command ranges with symmetric dynamics and reactive standing."""
from isaaclab.managers import EventTermCfg, RewardTermCfg
from isaaclab.utils import configclass
import torch

from ..w1196_v2.mdp import rewards as walking
from ..w1196_v2.mdp.gait import command_is_moving
from ..w1196_v6.body_env_cfg import configure_randomization
from ..w1196_v8.agents import W1196V8PPORunnerCfg
from ..w1196_v8.body_env_cfg import W1196V8EnvCfg
from ..w1196_yaw.runtime import randomize_friction
from .commands import FrameBalancedVelocityCommand
from .disturbances import HorizontalPerturbation, reset_recovery, relaxation, velocity_kick
from .exploration import STD_BOUNDS
from .symmetry import WalkingSymmetry


def quiet_pose(env):
    robot = env.scene['robot']
    error = (robot.data.joint_pos - robot.data.default_joint_pos).abs().sum(1)
    return error * (~command_is_moving(env, .05)) * (1. - relaxation(env))


def stance_multiplier(env):
    return 1. - (~command_is_moving(env, .05)) * relaxation(env)


def feet_x_distance(env, asset_cfg):
    return walking.feet_x_distance(env, asset_cfg) * stance_multiplier(env)


def feet_y_distance(env, asset_cfg, threshold):
    return walking.feet_y_distance(env, asset_cfg, threshold) * stance_multiplier(env)


def support_error(env, asset_cfg, sensor_cfg):
    """A disturbed zero-command robot may move its feet to recapture the extrapolated COM."""
    data = env.scene['robot'].data
    weights = env._v14_mass_fractions
    com = (data.body_com_pos_w * weights).sum(1)
    vel = (data.body_com_lin_vel_w * weights).sum(1)
    feet = data.body_pos_w[:, asset_cfg.body_ids]
    height = (com[:, 2] - feet[..., 2].mean(1)).clamp(min=.15, max=.65)
    extrapolated = com[:, :2] + vel[:, :2] * (height / abs(env.cfg.sim.gravity[2])).sqrt()[:, None]
    foot_a, foot_b = feet[:, 0, :2], feet[:, 1, :2]
    loads = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2] > 5.
    # Both loaded: nearest point on the segment. Single support: only that foot can contribute.
    span = foot_b - foot_a
    t = ((extrapolated - foot_a) * span).sum(1) / span.square().sum(1).clamp_min(1.e-6)
    t = torch.where(loads.all(1), t.clamp(0., 1.), loads[:, 1].float())
    distance = (extrapolated - foot_a - t[:, None] * span).norm(dim=1)
    cost = ((distance - .045) / .10).clamp(0., 1.)
    cost = torch.where(loads.any(1), cost, 1.)
    return cost * (~command_is_moving(env, .05)) * relaxation(env)


def configure(cfg):
    flat = cfg.scene.terrain.terrain_generator.sub_terrains['flat'].copy()
    flat.proportion = 1.
    cfg.scene.terrain.terrain_generator.sub_terrains = {'flat': flat}
    cfg.commands.base_velocity.class_type = FrameBalancedVelocityCommand
    cfg.commands.base_velocity.rel_standing_envs = .22
    gate = dict(command_threshold=.05, stop_transition_time=0.)
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.gait_phase.params.update(gate_by_cmd=True, **gate)
    for term in (cfg.rewards.gait, cfg.rewards.feet_clearance):
        term.params.update(moving_only=True, **gate)
    cfg.rewards.standing_joint_pos = RewardTermCfg(func=quiet_pose, weight=-1.)
    cfg.rewards.feet_x_distance.func = feet_x_distance
    cfg.rewards.feet_y_distance.func = feet_y_distance
    sensor = cfg.rewards.gait.params['sensor_cfg']
    feet = cfg.rewards.feet_x_distance.params['asset_cfg']
    cfg.rewards.standing_support = RewardTermCfg(func=support_error, weight=-.5,
        params={'asset_cfg': feet.copy(), 'sensor_cfg': sensor.copy()})
    cfg.rewards.walk_symmetry = RewardTermCfg(func=WalkingSymmetry, weight=1.,
        params={'sensor_cfg': sensor.copy(), 'sigma_rad': .12})
    cfg.events.push_robot.func = velocity_kick
    cfg.events.reset_recovery = EventTermCfg(func=reset_recovery, mode='reset')
    cfg.events.joint_friction = EventTermCfg(func=randomize_friction, mode='reset', params={'scale_range': (.8, 1.2)})
    params = dict(interval_s=(5., 9.), duration_s=(.20, .40), weight_fraction=(.08, .22),
                  anchor_displacement_m=(.03, .08), long_probability=.40,
                  long_duration_s=(.60, 1.), long_weight_fraction=(.08, .16),
                  strong_standing_probability=.20, strong_standing_weight_fraction=(.24, .31))
    dt = cfg.sim.dt * cfg.decimation
    cfg.events.horizontal_perturbation = EventTermCfg(func=HorizontalPerturbation, mode='interval',
        interval_range_s=(dt, dt), is_global_time=True, params=params)
    return dict(standing_fraction=.22, command_resampling_s=cfg.commands.base_velocity.resampling_time_range,
                command_ranges=dict(vx=cfg.commands.base_velocity.ranges.lin_vel_x,
                                    vy=cfg.commands.base_velocity.ranges.lin_vel_y,
                                    yaw=cfg.commands.base_velocity.ranges.ang_vel_z),
                command_sampling='V8 uniform walking axes; 22% staggered standing slots per control tick, independent of episode resets',
                nominal_pace='one jointly fitted vector per homologous pair',
                friction_multiplier=[.8, 1.2], friction_multiplier_is_measured=False,
                ppo_mirror_augmentation=True, ppo_mirror_loss_coeff=1., walking_symmetry_weight=1.,
                symmetry_sigma_rad=.12, half_stride_s=cfg.gait.period/2,
                symmetry_eligibility='straight forward or reverse: |vx| >= .10, |vy| <= .12, |wz| <= .35; both alternating loaded single supports at half-cycle lag',
                quiet_pose_weight=-1., quiet_pose_deadband_rad=0., phase_gate=gate,
                disturbed_stand_support_cost_weight=-.5, support_radius_m=.045,
                post_disturbance_recovery_s=.65, final_recovery_fade_s=.30,
                velocity_kick_mps_per_axis=cfg.events.push_robot.params['velocity_range'],
                velocity_kick_interval_s=cfg.events.push_robot.interval_range_s,
                horizontal_perturbation=params, perturbation_modes=['uniform-direction horizontal force',
                'moving anchor with force-limited spring and damper'], ordinary_tether_fraction=.5, strong_standing_mode='constant force, body-relative four directions ±12 deg',
                spring_per_unit_mass_s2=55., damping_per_unit_mass_per_s=3.,
                force_reference='nominal total mass times gravity', gait_period_s=cfg.gait.period)


@configclass
class W1196V14EnvCfg(W1196V8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_randomization(self, 'per_joint')
        configure(self)


@configclass
class W1196V14PPORunnerCfg(W1196V8PPORunnerCfg):
    experiment_name = 'w1196_v14_flat_walk'
    run_name = 'scratch_paired_pace'
    exploration_std_bounds = STD_BOUNDS

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = self.exploration_std_bounds[1]
