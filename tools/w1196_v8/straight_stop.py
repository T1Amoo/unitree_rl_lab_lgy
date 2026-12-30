"""Flat V8 continuation with straight-line starts and braking at a range of phases."""
import math

import torch
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.managers import EventTermCfg, RewardTermCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_yaw import runtime as yaw
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import mdp


class StraightStopCommand(UniformVelocityCommand):
    """30% of 10 s samples use stop, straight cruise, stop, straight restart."""
    short_given_script = .5

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.scripted = torch.zeros_like(self.is_standing_env)
        self.speed = torch.zeros_like(self.time_left)
        self.start = self.speed.clone()
        self.release = self.speed.clone()
        self.restart = self.speed.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        u = torch.rand(len(env_ids), 8, device=self.device)
        self.scripted[env_ids] = u[:, 0] < .30
        fwd = torch.where(u[:, 2] < .5, .5, .1+.4*u[:, 3])
        back = torch.where(u[:, 2] < .5, -.3, -.1-.2*u[:, 3])
        self.speed[env_ids] = torch.where(u[:, 1] < .5, fwd, back)
        self.start[env_ids] = 1.0 + .8*u[:, 4]
        duration = torch.where(u[:, 5] < self.short_given_script, .6 + .5*u[:, 6], 3. + 1.5*u[:, 6])
        self.release[env_ids] = self.start[env_ids] + duration
        self.restart[env_ids] = self.release[env_ids] + 2.2 + .5*u[:, 7]
        self.vel_command_b[env_ids] *= (~self.scripted[env_ids, None]).float()

    def _update_command(self):
        super()._update_command()
        age = self.cfg.resampling_time_range[1] - self.time_left
        moving = ((age >= self.start) & (age < self.release)) | (age >= self.restart)
        x = torch.where(moving, self.speed, 0.)
        self.vel_command_b[:, 0] = torch.where(self.scripted, x, self.vel_command_b[:, 0])
        self.vel_command_b[:, 1:] *= (~self.scripted[:, None]).float()
        self.is_standing_env[:] = torch.where(self.scripted, ~moving, self.is_standing_env)


def transition(env):
    """Reward time refers to the command of the step just executed."""
    step = env.common_step_counter
    state = getattr(env, '_v8_straight_stop', None)
    if state is not None and state['step'] == step:
        return state
    cmd = env.command_manager.get_command('base_velocity')
    moving = cmd.norm(dim=-1) >= .01
    straight = (cmd[:, 0].abs() >= .09) & (cmd[:, 1].abs() < .001) & (cmd[:, 2].abs() < .001)
    now = env.episode_length_buf.float()*env.step_dt
    if state is None:
        state = dict(moving=torch.zeros_like(moving), start=now-1000., stop=now-1000.,
                     straight_count=torch.zeros_like(env.episode_length_buf), sign=torch.zeros_like(now))
        env._v8_straight_stop = state
    reset = env.episode_length_buf <= 1
    recent_move = state['moving'] & ~reset
    start = torch.where(reset, now-1000., state['start'])
    stop = torch.where(reset, now-1000., state['stop'])
    state['start'] = torch.where(moving & ~recent_move, now, start)
    state['stop'] = torch.where(~moving & recent_move, now, stop)
    same_direction = state['sign'] == cmd[:, 0].sign()
    count = torch.where(~reset & same_direction, state['straight_count'], 0)
    state['straight_count'] = torch.where(straight, count+1, 0)
    state['sign'] = cmd[:, 0].sign()
    state['moving'] = moving
    state['start_age'] = now-state['start']
    age = state['stop_age'] = now-state['stop']
    state['settle'] = (~moving) * ((age-.8)/.4).clamp(0.,1.)
    state['step'] = step
    return state


def net_straight_heading(env):
    error, valid = yaw.cycle_error(env)
    steps = round(2*env.cfg.gait.period/env.step_dt)
    valid = valid & (transition(env)['straight_count'] >= steps)
    return (error/math.radians(4.)).square().clamp(max=1.) * valid


def standing_pose(env):
    return transition(env)['settle'] * mdp.joint_deviation_l1(env)


def settled_support(env, sensor_cfg, full_force_n, joint_speed_rms):
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    support = (force.amin(dim=1) / full_force_n).clamp(0., 1.)
    speed_sq = env.scene['robot'].data.joint_vel.square().mean(dim=1)
    return transition(env)['settle'] * support * torch.exp(-speed_sq/joint_speed_rms**2)


def transition_balance(env, start_tilt_deg=10., brake_tilt_deg=10.):
    state = transition(env)
    data = env.scene['robot'].data
    braking = ~state['moving'] & (state['stop_age'] <= 2.)
    starting = state['moving'] & (state['start_age'] <= 1.2)
    # Allow ordinary launch lean, penalize larger tilt and roll/pitch rate.
    tilt = torch.linalg.vector_norm(data.projected_gravity_b[:, :2], dim=-1)
    tilt_excess = torch.where(braking, tilt - math.sin(math.radians(brake_tilt_deg)),
                              tilt - math.sin(math.radians(start_tilt_deg)))
    tilt_cost = (tilt_excess.clamp_min(0.)/.18).square().clamp(max=1.)
    omega = data.root_ang_vel_b[:, :2].norm(dim=-1)
    rate_cost = ((omega-1.5).clamp_min(0.)/1.5).square().clamp(max=1.)
    residual = (data.root_lin_vel_w[:, :2].norm(dim=-1)/.30).square().clamp(max=1.)
    brake_weight = ((state['stop_age']-.1)/.5).clamp(0.,1.)
    return (starting | braking) * (.55*tilt_cost + .20*rate_cost) + braking*.25*brake_weight*residual


def configure(cfg, contract):
    c = cfg.commands.base_velocity
    assert c.resampling_time_range == (10.,10.) and not c.heading_command
    c.class_type = StraightStopCommand
    cfg.events.yaw_history_reset = EventTermCfg(func=yaw.reset_history, mode='reset')
    cfg.rewards.net_straight_heading = RewardTermCfg(func=net_straight_heading, weight=-.10)
    tilt_params = dict(start_tilt_deg=10., brake_tilt_deg=5.)
    cfg.rewards.transition_balance = RewardTermCfg(func=transition_balance, weight=-.25, params=tilt_params)
    cfg.rewards.standing_joint_pos.func = standing_pose
    cfg.rewards.standing_joint_pos.params = {}
    support = cfg.rewards.quiet_loaded_stance
    support.func = settled_support
    for k in ('command_threshold','stop_transition_time'):
        del support.params[k]
    contract.update(scripted_fraction=.30, native_fraction=.70, forward_given_script=.5,
                    short_given_script=.5, brake_hold_s=[2.2,2.7], stand_blend_after_brake_s=[.8,1.2],
                    net_straight_heading_weight=-.10, heading_window_s=2*cfg.gait.period,
                    heading_scale_deg=4., heading_cost_cap=1., transition_balance_weight=-.25,
                    launch_window_s=1.2, brake_window_s=2., phase_start='free running', **tilt_params)


def verify(env, export, contract):
    term = env.command_manager.get_term('base_velocity')
    assert isinstance(term, StraightStopCommand)
    assert set(('net_straight_heading','transition_balance','standing_joint_pos',
                'quiet_loaded_stance')).issubset(env.reward_manager.active_terms)
    assert env.reward_manager.get_term_cfg('net_straight_heading').weight == -.10
    balance = env.reward_manager.get_term_cfg('transition_balance')
    assert balance.weight == -.25 and balance.params == dict(start_tilt_deg=10., brake_tilt_deg=5.)
    params = export['observations']['gait_phase']['params']
    assert params == dict(gate_by_cmd=True, command_threshold=.01, stop_transition_time=.4)
    assert export['commands']['base_velocity']['ranges']['lin_vel_x'] == [-.3,.5]
    return dict(passed=True, command_class=type(term).__name__, actor_gate=params,
                heading_window_steps=round(contract['heading_window_s']/env.step_dt), **balance.params)
