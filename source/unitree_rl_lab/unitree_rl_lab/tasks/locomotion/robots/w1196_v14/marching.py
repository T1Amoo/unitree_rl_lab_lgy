"""Always-clocked V14 walking expert with the six paired PACE actuator fits."""
import math

import torch
from isaaclab.managers import EventTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from ..w1196_v2.body_env_cfg import BodyGaitCfg
from ..w1196_v6.body_env_cfg import configure_randomization
from ..w1196_v8.body_env_cfg import W1196V8EnvCfg
from ..w1196_yaw.runtime import randomize_friction
from .commands import FrameBalancedVelocityCommand
from .symmetry import WalkingSymmetry


@configclass
class ContinuousGaitCfg(BodyGaitCfg):
    continuous_clock: bool = True


class MarchingCommand(FrameBalancedVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        ticks = env.cfg.gait.period / env.step_dt
        self.period_ticks = round(ticks)
        if not math.isclose(ticks, self.period_ticks):
            raise ValueError('V14 marching needs a whole number of control ticks per gait period')
        # Random initial phase for each robot. Commands, terminations and resets never restart the clock.
        self.gait_offsets = torch.randint(self.period_ticks, (env.num_envs,), device=env.device)

    def gait_phase(self):
        tick = self._env.common_step_counter
        return ((tick + self.gait_offsets) % self.period_ticks) / self.period_ticks


def configure(cfg):
    flat = cfg.scene.terrain.terrain_generator.sub_terrains['flat'].copy()
    flat.proportion = 1.
    cfg.scene.terrain.terrain_generator.sub_terrains = {'flat': flat}
    cfg.gait = ContinuousGaitCfg()
    cfg.commands.base_velocity.class_type = MarchingCommand
    cfg.commands.base_velocity.rel_standing_envs = .22
    cfg.events.joint_friction = EventTermCfg(func=randomize_friction, mode='reset', params={'scale_range': (.8, 1.2)})
    sensor = cfg.rewards.gait.params['sensor_cfg'].copy()
    cfg.rewards.walk_symmetry = RewardTermCfg(func=WalkingSymmetry, weight=1.,
        params={'sensor_cfg': sensor, 'sigma_rad': .12, 'include_marching': True})
    ranges = cfg.commands.base_velocity.ranges
    return dict(variant='marching', changes=['paired PACE nominal parameters for homologous joints',
                'always-on phase from global simulation ticks with independent initial phase per robot',
                'frame-balanced 22 percent in-place marching commands', 'half-cycle alternating joint symmetry',
                'episode-specific joint friction', 'bounded PPO exploration'], gait_period_s=cfg.gait.period,
                stance_ratio=cfg.gait.stance_ratio, feet_offsets=cfg.gait.feet_offset, phase_gate=False,
                zero_command_frame_fraction=.22, zero_command_objective='alternate loaded feet in place',
                command_ranges=dict(vx=ranges.lin_vel_x, vy=ranges.lin_vel_y, yaw=ranges.ang_vel_z),
                command_resampling_s=cfg.commands.base_velocity.resampling_time_range,
                gait_weight=cfg.rewards.gait.weight, clearance_weight=cfg.rewards.feet_clearance.weight,
                clearance_target_m=cfg.rewards.feet_clearance.params['target_height'], quiet_pose_weight=0.,
                friction_multiplier=[.8, 1.2], ppo_mirror_augmentation=True, ppo_mirror_loss_coeff=1.,
                walking_symmetry_weight=1., symmetry_sigma_rad=.12, symmetry_also_on_zero=True,
                velocity_kick_interval_s=cfg.events.push_robot.interval_range_s,
                velocity_kick_mps_per_axis=cfg.events.push_robot.params['velocity_range'])


@configclass
class MarchingEnvCfg(W1196V8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_randomization(self, 'per_joint')
        configure(self)


@torch.no_grad()
def verify(env, export, contract, *, v17=False, heading_gain=.5):
    from .verify import symmetry_fixture

    assert contract['variant'] == 'marching' and export['gait_period'] == .6
    assert list(env.cfg.scene.terrain.terrain_generator.sub_terrains) == ['flat']
    actor_phase = env.cfg.observations.policy.gait_phase
    critic_phase = env.cfg.observations.critic.gait_phase
    assert not export['observations']['gait_phase']['params'].get('gate_by_cmd', False)
    robot = env.scene['robot']
    for i in range(1, 7):
        left, right = (robot.actuators[f'{side}{i}'] for side in 'LR')
        for attr in ('stiffness', 'damping', 'armature', 'friction', 'dynamic_friction', 'viscous_friction',
                     'effort_limit', 'velocity_limit', '_saturation_effort'):
            torch.testing.assert_close(getattr(left, attr), getattr(right, attr))
    assert not {'standing_joint_pos', 'standing_support'}.intersection(env.reward_manager.active_terms)
    gait, clearance, symmetry = [env.reward_manager.get_term_cfg(term)
                                 for term in ('gait', 'feet_clearance', 'walk_symmetry')]
    assert symmetry.func.lag == 15 and symmetry.weight == 1. and symmetry.params['include_marching']
    profile = contract.get('walking_reward_profile')
    gap4 = profile == 'directional_clearance_lateral_gap4'
    gap3 = profile == 'directional_clearance_lateral025_gap3'
    ramp3to2 = profile == 'directional_clearance_lateral025_ramp3to2'
    mixed_clearance = gap3 or gap4 or ramp3to2
    lateral_clearance = profile == 'directional_clearance_lateral_gap' or mixed_clearance
    directional_tracking = profile == 'directional_clearance' or lateral_clearance
    assert ('lateral_sole_gap' in env.reward_manager.active_terms) == lateral_clearance
    if lateral_clearance:
        lateral_term = env.reward_manager.get_term_cfg('lateral_sole_gap')
        if mixed_clearance:
            assert lateral_term.func.__name__ == 'mixed_lateral_sole_gap' and lateral_term.weight == -1.
            expected = {
                'margin': .04, 'critical_margin': .025 if gap3 else .02,
                'critical_scale': 6. if gap3 else 1.5, 'full_weight_vy': .05}
            if ramp3to2:
                expected = dict(margin=.03, critical_margin=.02, ramp_width=.01, critical_scale=4., full_weight_vy=.05)
            assert {k: v for k, v in lateral_term.params.items() if k != 'asset_cfg'} == expected
        else:
            assert lateral_term.weight == -.5 and lateral_term.params['margin'] == .02
        assert list(lateral_term.params['asset_cfg'].body_names) == ['Link_R6', 'Link_L6']
    assert gait.weight == contract['gait_weight'] == 1.
    assert clearance.weight == contract['clearance_weight'] == (1.15 if directional_tracking else 1.)
    if v17:
        assert clearance.func.__name__ == 'sole_clearance' and clearance.params['target_height'] == .035
    else:
        assert clearance.params['target_height'] == contract['clearance_target_m'] == .06
    assert not any(term.params.get('moving_only', False) for term in (gait, clearance))
    command = env.command_manager.get_command('base_velocity')
    sampler = env.command_manager.get_term('base_velocity')
    heading_evidence = None
    if contract.get("heading_command"):
        from isaaclab.utils.math import wrap_to_pi
        moving = ~sampler.is_standing_env
        assert sampler.cfg.heading_command
        if v17:
            straight = sampler.straight & moving
            assert straight.any() and not sampler.is_heading_env[straight].any()
            assert not command[straight, 1:].any()
            speeds = command[straight, 0]
            valid = (speeds == .3) | (speeds == .5)
            if sampler.straight_fraction > .20:
                assert (speeds == -.3).any()
                valid |= speeds == -.3
            assert valid.all()
            assert sampler.is_heading_env[~straight].all()
        else:
            assert sampler.is_heading_env.all()
        assert sampler.cfg.heading_control_stiffness == heading_gain
        expected = (heading_gain * wrap_to_pi(sampler.heading_target - robot.data.heading_w)).clamp(*sampler.cfg.ranges.ang_vel_z)
        if v17:
            expected[straight] = 0.
        torch.testing.assert_close(command[moving, 2], expected[moving], atol=1e-5, rtol=1e-5)
        assert not command[~moving].any()
        yaw = command[moving, 2]
        heading_evidence = dict(moving_count=int(moving.sum()), standing_count=int((~moving).sum()),
                                max_abs_error=float((yaw-expected[moving]).abs().max()),
                                min_yaw_rate=float(yaw.min()), max_yaw_rate=float(yaw.max()))
    if mixed_clearance:
        limit = .25 if gap3 or ramp3to2 else .15
        assert tuple(contract['command_ranges']['vy']) == (-limit, limit)
        for configured in (sampler.cfg.ranges.lin_vel_y, sampler.cfg.limit_ranges.lin_vel_y,
                           export['commands']['base_velocity']['ranges']['lin_vel_y']):
            assert all(math.isclose(actual, expected, abs_tol=1.e-7) for actual, expected
                       in zip(configured, (-limit, limit), strict=True))
        assert command[:, 1].abs().max() <= limit + 1.e-7
        if env.num_envs >= 512:
            # Initial commands must exercise both ends of the uniform draw.
            assert command[:, 1].min() < -limit + .02 and command[:, 1].max() > limit - .02
    zero_fraction = float((command == 0.).all(1).float().mean())
    assert abs(zero_fraction - .22) <= 2. / env.num_envs
    start_tick = env.common_step_counter
    episode_ticks = env.episode_length_buf.clone()
    original_command = command.clone()
    try:
        if directional_tracking:
            xy = env.reward_manager.get_term_cfg('track_lin_vel_xy')
            yaw = env.reward_manager.get_term_cfg('track_ang_vel_z')
            assert xy.weight == yaw.weight == 1.
            assert (xy.params['std'], xy.params['std_backward'], xy.params['std_y']) == (.25, .15, .15)
            assert yaw.func.__name__ == 'track_ang_vel_z_exp'
            # Exercise the resolved reward terms on the initialized environments without a physics step.
            velocity = robot.data.root_lin_vel_b[:, :2]
            yaw_rate = robot.data.root_ang_vel_b[:, 2]
            command[:, :2] = velocity
            command[:, 2] = yaw_rate
            for term in (xy, yaw):
                torch.testing.assert_close(term.func(env, **term.params), torch.ones_like(yaw_rate))
            for x, y, x_width in ((.25, 0., .25), (-.15, 0., .15), (0., .15, .15), (0., -.15, .15)):
                command[:, 0] = x
                command[:, 1] = y
                command[:, 2] = .5
                expected_xy = torch.exp(-((x - velocity[:, 0]) / x_width).square()
                                        - ((y - velocity[:, 1]) / .15).square())
                torch.testing.assert_close(xy.func(env, **xy.params), expected_xy)
                torch.testing.assert_close(yaw.func(env, **yaw.params), torch.exp(-((.5 - yaw_rate) / .5).square()))
        command.zero_()
        angle = sampler.gait_phase() * (2. * torch.pi)
        expected = torch.stack((angle.sin(), angle.cos()), dim=1)
        for term in (actor_phase, critic_phase):
            torch.testing.assert_close(term.func(env, **term.params), expected)
        zero_rewards = [term.func(env, **term.params).clone() for term in (gait, clearance)]
        assert all(value.abs().amax() > 0. for value in zero_rewards)
        command[:, 0] = .3
        for term, zero_reward in zip((gait, clearance), zero_rewards):
            torch.testing.assert_close(term.func(env, **term.params), zero_reward)
        torch.testing.assert_close(actor_phase.func(env, **actor_phase.params), expected)
        command.zero_()
        env.common_step_counter += sampler.period_ticks // 2
        env.episode_length_buf.zero_()
        phase_later = actor_phase.func(env, **actor_phase.params)
        torch.testing.assert_close(phase_later, -expected, atol=1.e-5, rtol=1.e-5)
    finally:
        command.copy_(original_command)
        env.episode_length_buf.copy_(episode_ticks)
        env.common_step_counter = start_tick
    return dict(matched_nominal_joint_physics=True, flat_only=True, phase_continuous_at_zero=True,
                heading_feedback=heading_evidence,
                checked_directional_tracking=directional_tracking,
                checked_lateral_sole_clearance=lateral_clearance, checked_gap4_sampler_and_export=gap4,
                checked_gap3_sampler_and_export=gap3, checked_ramp3to2_sampler_and_export=ramp3to2,
                clearance_weight=clearance.weight,
                phase_advances_half_cycle_across_command_edges_and_episode_timer_reset=True,
                same_rewards_zero_and_moving=True, zero_reward_mean=[float(x.mean()) for x in zero_rewards],
                measured_zero_command_frame_fraction=zero_fraction, ticks_per_cycle=sampler.period_ticks,
                symmetry_fixture=symmetry_fixture(), quiet_posture_reward=False)
