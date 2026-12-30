"""Phase-free locomotion and recovery, trained on-policy from generic physical initial states."""
from isaaclab.envs.mdp import action_rate_l2, joint_deviation_l1
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from ...mdp.rewards import feet_too_near
from ..w1196_v6.body_env_cfg import configure_randomization, zero_bias_event
from ..w1196_v8.body_env_cfg import W1196V8EnvCfg
from ..w1196_v14.configuration import W1196V14PPORunnerCfg
from ..w1196_v15.configuration import StandingPerturbation, reset_standing_recovery, velocity_increment
from ..w1196_yaw.runtime import randomize_friction
from .commands import configure_leggedlab_commands
from .standing import (
    biped_air_time, early_termination, feet_in_flight, reset_generic_base,
    tracking_xy_yaw_frame, tracking_yaw_world, zero_phase,
)


@configclass
class W1196V16EnvCfg(W1196V8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_randomization(self, 'per_joint')
        self.events.joint_zero_bias = zero_bias_event(.5)
        flat = self.scene.terrain.terrain_generator.sub_terrains['flat'].copy()
        flat.proportion = 1.
        self.scene.terrain.terrain_generator.sub_terrains = {'flat': flat}
        self.curriculum.lin_vel_cmd_levels = self.curriculum.ang_vel_cmd_levels = None
        cmd = self.commands.base_velocity
        configure_leggedlab_commands(cmd)
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase.func = zero_phase
            group.gait_phase.params = {'constant_zero': True}
            group.gait_phase.noise = None

        events = self.events
        events.reset_base = EventTermCfg(func=reset_generic_base, mode='reset',
            params={'moving_fraction': .25, 'speed_range': (.08, .40)})
        events.reset_robot_joints.params.update(position_range=(-.04, .04), velocity_range=(-.15, .15))
        events.reset_recovery = EventTermCfg(func=reset_standing_recovery, mode='reset')
        events.joint_friction = EventTermCfg(func=randomize_friction, mode='reset', params={'scale_range': (.8, 1.2)})
        dt = self.sim.dt * self.decimation
        events.horizontal_perturbation = EventTermCfg(func=StandingPerturbation, mode='interval',
            interval_range_s=(dt, dt), is_global_time=True, params=dict(interval_s=(3.5, 6.), duration_s=(.15, .40),
            weight_fraction=(.04, .24), anchor_displacement_m=(.03, .15), long_probability=.55,
            long_duration_s=(.45, .95), long_weight_fraction=(.06, .23), strong_standing_probability=.45,
            strong_standing_weight_fraction=(.24, .36)))
        events.push_robot = EventTermCfg(func=velocity_increment, mode='interval', interval_range_s=(5., 8.),
                                        params={'max_speed': .55})

        rewards = self.rewards
        # V14 marching adds half-cycle symmetry to this shared baseline.
        # Without a phase signal, omit that term and the two clock-based terms below.
        rewards.gait = None
        rewards.feet_clearance = None
        rewards.alive = None
        # Use G1's forward sigma/maximum-speed ratio (.5/1.0) on each translation
        # axis. Preserve its turn ratio (.5/1.57) on the yaw command range.
        ranges = cmd.ranges
        rewards.track_lin_vel_xy = RewardTermCfg(func=tracking_xy_yaw_frame, weight=1.0, params={
            'std_forward': .5 * ranges.lin_vel_x[1],
            'std_backward': .5 * abs(ranges.lin_vel_x[0]),
            'std_y': .5 * ranges.lin_vel_y[1],
        })
        rewards.track_ang_vel_z = RewardTermCfg(func=tracking_yaw_world, weight=1.0,
            params={'std': .5 * ranges.ang_vel_z[1] / 1.57})
        # RewardManager applies dt=.02, so a non-timeout failure costs four once.
        rewards.early_termination = RewardTermCfg(func=early_termination, weight=-200.)

        feet = ['Link_R6', 'Link_L6']
        rewards.feet_air_time = RewardTermCfg(func=biped_air_time, weight=.15, params={
            'sensor_cfg': SceneEntityCfg('contact_forces', body_names=feet), 'threshold': .4})
        rewards.fly = RewardTermCfg(func=feet_in_flight, weight=-1., params={
            'sensor_cfg': SceneEntityCfg('contact_forces', body_names=feet), 'threshold': 1.})
        rewards.action_rate = RewardTermCfg(func=action_rate_l2, weight=-.01)
        rewards.action_acc = None
        rewards.joint_vel = None
        rewards.feet_x_distance = None
        rewards.feet_y_distance = None
        rewards.feet_too_near = RewardTermCfg(func=feet_too_near, weight=-2., params={
            'asset_cfg': SceneEntityCfg('robot', body_names=feet), 'threshold': .20})
        rewards.joint_deviation_hip = RewardTermCfg(func=joint_deviation_l1, weight=-.15, params={
            'asset_cfg': SceneEntityCfg('robot', joint_names='joint_[LR]2')})
        rewards.joint_deviation_legs.params = {
            'asset_cfg': SceneEntityCfg('robot', joint_names='joint_[LR][1456]')}
        rewards.joint_deviation_legs.weight = -.02


@configclass
class W1196V16RunnerCfg(W1196V14PPORunnerCfg):
    experiment_name = 'w1196_v16_low_speed'
    run_name = 'scratch_phase_free_paired_pace'
