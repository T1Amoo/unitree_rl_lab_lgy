"""IsaacLab integration. No change to official PACE compute or hardware PD."""
import torch
from .math import HeadingHistory, heading_and_rate, net_yaw_cost, sample_friction


def command(env):
    return env.command_manager.get_command('base_velocity')


def geometry(env):
    data = env.scene['robot'].data
    return heading_and_rate(data.root_quat_w, data.root_ang_vel_w)


def track_yaw(env):
    _, rate, valid = geometry(env)
    return torch.exp(-4*(rate-command(env)[:, 2]).square())*valid


def no_yaw_command(env):
    _, rate, valid = geometry(env)
    return rate.square()*(command(env)[:, 2].abs() < 1.e-3)*valid


def reset_history(env, env_ids):
    state = getattr(env, '_w1196_heading_history', None)
    if state is not None:
        state['history'].reset(env_ids)
        state['last_step'] = -1


def cycle_error(env):
    state = getattr(env, '_w1196_heading_history', None)
    if state is None:
        max_period = getattr(env.cfg.gait, "fast_forward_period", env.cfg.gait.period)
        steps = round(2*max_period/env.step_dt)
        assert abs(steps*env.step_dt-2*max_period) < 1.e-6
        state = dict(history=HeadingHistory(env.num_envs, steps, env.step_dt, env.device), last_step=-1)
        env._w1196_heading_history = state
    if state['last_step'] != env.common_step_counter:
        heading, _, valid = geometry(env)
        lengths = None
        if hasattr(env.cfg.gait, 'fast_forward_period'):
            lengths = (2*env.command_manager.get_term('base_velocity').current_period()/env.step_dt).round().long()
        state['result'] = state['history'].push(heading, command(env), valid, lengths)
        state['last_step'] = env.common_step_counter
    return state['result']


def net_yaw(env):
    error, valid = cycle_error(env)
    return net_yaw_cost(error, valid)


def randomize_friction(env, env_ids, scale_range=(.8, 1.2)):
    robot = env.scene['robot']
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    nominal = torch.stack((robot.data.default_joint_friction_coeff,
                           robot.data.default_joint_dynamic_friction_coeff,
                           robot.data.default_joint_viscous_friction_coeff), -1)
    values, factors = sample_friction(nominal, ids, scale_range)
    robot.write_joint_friction_coefficient_to_sim(values[..., 0], values[..., 1], values[..., 2], env_ids=ids)
    if not hasattr(env, 'joint_friction_factors'):
        env.joint_friction_factors = torch.ones_like(nominal)
    env.joint_friction_factors[ids] = factors


def metrics(env, env_ids):
    # Curriculum logging must not insert samples during an environment reset.
    state = getattr(env, '_w1196_heading_history', None)
    zero = torch.tensor(0., device=env.device)
    if state is None or 'result' not in state:
        return {'net_error_deg_per_cycle':zero, 'signed_error_deg_per_cycle':zero, 'valid_fraction':zero}
    error, valid = state['result']
    e, v = error[env_ids], valid[env_ids]
    return {'net_error_deg_per_cycle': (torch.rad2deg(e).abs()/2*v).sum()/v.sum().clamp_min(1),
            'signed_error_deg_per_cycle': (torch.rad2deg(e)/2*v).sum()/v.sum().clamp_min(1),
            'valid_fraction':v.float().mean()}
