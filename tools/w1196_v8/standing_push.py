"""Finite horizontal base forces for zero-command recovery in the flat V8 continuation."""
import math
import torch

from isaaclab.managers import EventTermCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.gait import command_is_moving
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2_stop.rewards import standing_joint_pos_l1


def configure(cfg):
    settings = dict(command_threshold=0.05, first_delay_s=(1.0, 2.0), onset_interval_s=(2.0, 4.0),
                    duration_s=(0.12, 0.24), weight_fraction=(0.08, 0.20), recovery_s=0.60)
    dt = cfg.sim.dt * cfg.decimation
    cfg.events.standing_push = EventTermCfg(func=standing_push, mode='interval',
        interval_range_s=(dt, dt), is_global_time=True, params=settings)
    pose = cfg.rewards.standing_joint_pos
    pose.func = recovery_pose_cost
    pose.params['recovery_scale'] = 0.25
    return dict(**settings, recovery_pose_scale=0.25, force_frame='world horizontal at base COM',
                reference_weight='nominal total articulated mass times gravity')


def recovery_pose_cost(env, command_threshold, stop_transition_time, recovery_scale):
    pose = standing_joint_pos_l1(env, command_threshold, stop_transition_time)
    state = getattr(env, '_standing_push', None)
    if state is None:
        return pose
    return torch.where(state['recovery'] > 0, recovery_scale * pose, pose)


def standing_push(env, env_ids, command_threshold, first_delay_s, onset_interval_s,
                  duration_s, weight_fraction, recovery_s):
    """Called after command resampling, before the next four physics substeps."""
    assert env_ids is None
    robot = env.scene['robot']
    standing = ~command_is_moving(env, command_threshold)
    state = getattr(env, '_standing_push', None)
    if state is None:
        zeros = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        body_ids, _ = robot.find_bodies('base')
        assert len(body_ids) == 1
        weight = robot.data.default_mass.to(env.device).sum(dim=1) * abs(env.cfg.sim.gravity[2])
        state = env._standing_push = dict(delay=zeros.clone(), pulse=zeros.clone(), recovery=zeros.clone(),
            standing=torch.zeros_like(standing), force=torch.zeros(env.num_envs, 1, 3, device=env.device),
            body_ids=body_ids, weight=weight, onsets=zeros.clone())

    def steps(bounds, count):
        return torch.randint(round(bounds[0]/env.step_dt), round(bounds[1]/env.step_dt)+1,
                             (count,), device=env.device)
    fresh = (env.episode_length_buf == 0) | ~state['standing']
    entering = torch.where(standing & fresh)[0]
    state['delay'][entering] = steps(first_delay_s, entering.numel())
    clear = fresh | ~standing
    state['pulse'][clear] = 0
    state['recovery'][clear] = 0
    state['standing'] = standing
    starts = torch.where(standing & (state['delay'] <= 0))[0]
    count = starts.numel()
    angle = torch.rand(count, device=env.device) * (2 * math.pi)
    magnitude = torch.empty_like(angle).uniform_(*weight_fraction) * state['weight'][starts]
    state['force'][starts, 0, 0] = angle.cos() * magnitude
    state['force'][starts, 0, 1] = angle.sin() * magnitude
    state['delay'][starts] = steps(onset_interval_s, count)
    state['pulse'][starts] = steps(duration_s, count)
    # The reward reads this counter after the next physics step, before the next event.
    state['recovery'].sub_(1).clamp_min_(0)
    state['recovery'][starts] = state['pulse'][starts] + round(recovery_s/env.step_dt)
    active = standing & (state['pulse'] > 0)
    forces = torch.where(active[:, None, None], state['force'], 0.0)
    robot.permanent_wrench_composer.set_forces_and_torques(forces=forces, body_ids=state['body_ids'], is_global=True)
    state['onsets'][starts] += 1
    state['delay'].sub_(1).clamp_min_(0)
    state['pulse'].sub_(1).clamp_min_(0)
