"""Posture repair for V10; retains nominal actuators, phase and action mapping."""
import torch
from . import posture_math as math
from .rewards import phases,command
from .running_math import duty_from_command


def cycle_stats(env):
    state=getattr(env,'_v10_posture_history',None)
    if state is None:
        robot=env.scene['robot']
        ids=[robot.joint_names.index('joint_'+side+str(j)) for side in 'RL' for j in [1,4,5]]
        max_period = getattr(env.cfg.gait, "fast_forward_period", env.cfg.gait.period)
        steps=round(max_period/env.step_dt)
        assert abs(steps*env.step_dt-max_period)<1e-7
        state={'history':math.CycleHistory(env.num_envs,steps,env.device),
               'ids':ids,'last_step':-1,'previous_episode':env.episode_length_buf.clone()}
        env._v10_posture_history=state
    step=env.common_step_counter
    if state['last_step']!=step:
        episode=env.episode_length_buf
        reset=(episode<state['previous_episode']) | (episode==0)
        state['history'].reset(reset)
        lengths = None
        if hasattr(env.cfg.gait, 'fast_forward_period'):
            lengths = (env.command_manager.get_term('base_velocity').current_period()/env.step_dt).round().long()
        state['result']=state['history'].push(env.scene['robot'].data.joint_pos[:,state['ids']],command(env),lengths)
        state['last_step']=step;state['previous_episode']=episode.clone()
    return state['result']


def cycle_symmetry(env):
    mean,valid,span=cycle_stats(env)
    return math.cycle_asymmetry_cost(mean,command(env),valid,span)


def knee_flexion(env, asset_cfg):
    knees=env.scene[asset_cfg.name].data.joint_pos[:,asset_cfg.joint_ids]
    return math.knee_cost(knees,phases(env),duty_from_command(command(env)))


def orientation(env):
    return math.orientation_cost(env.scene['robot'].data.projected_gravity_b,command(env))
