"""W1196 stationary pull recovery with the 76600 walking distribution."""
import math

import torch
from isaaclab.envs.mdp.events import push_by_setting_velocity
from isaaclab.managers import RewardTermCfg
from isaaclab.utils.math import quat_apply
from w1196_v8 import recovery_step


def zero_command(command):
    return (command == 0).all(dim=-1)


def walking_velocity_kick(env, env_ids, velocity_range):
    command = env.command_manager.get_term('base_velocity')
    moving_ids = env_ids[~zero_command(command.command[env_ids])]
    if moving_ids.numel():
        push_by_setting_velocity(env, moving_ids, velocity_range)
        if 'walking_velocity_kicks' in command.metrics:
            command.metrics['walking_velocity_kicks'][moving_ids] += 1


def all_command_velocity_kick(env, env_ids, velocity_range):
    command = env.command_manager.get_term('base_velocity')
    stand = zero_command(command.command[env_ids])
    stand_ids = env_ids[stand]
    data = env.scene['robot'].data
    before = data.root_vel_w[stand_ids, :2]
    push_by_setting_velocity(env, env_ids, velocity_range)
    delta = (data.root_vel_w[stand_ids, :2] - before).norm(dim=1)
    metrics = command.metrics
    if 'standing_velocity_kicks' not in metrics:
        for key in ('standing_velocity_kicks', 'standing_kick_peak_delta_xy_mps'):
            metrics[key] = torch.zeros(env.num_envs, device=env.device)
    metrics['standing_velocity_kicks'][stand_ids] += 1
    peak = metrics['standing_kick_peak_delta_xy_mps']
    peak[stand_ids] = torch.maximum(peak[stand_ids], delta)
    if 'walking_velocity_kicks' in metrics:
        metrics['walking_velocity_kicks'][env_ids[~stand]] += 1


def standing_pose_cost(env, deadband):
    command = env.command_manager.get_command('base_velocity')
    data = env.scene['robot'].data
    offsets = (data.joint_pos - data.default_joint_pos).abs()
    rest_cost = (offsets - deadband).clamp_min(0).sum(1) * (1 - recovery_step.state(env)['relax'])
    baseline_cost = offsets.sum(1) * (command.norm(dim=1) < .05)
    return torch.where(zero_command(command), rest_cost, baseline_cost)


def configure(cfg, contract, *, standing_velocity_kick=False):
    # Command sampling, including the 10% standing draw, comes from the parent task.
    cfg.events.push_robot.func = all_command_velocity_kick if standing_velocity_kick else walking_velocity_kick
    cfg.rewards.standing_joint_pos.func = standing_pose_cost
    cfg.events.standing_push.func = apply_pull
    cfg.rewards.pull_step = RewardTermCfg(func=step_reward, weight=1.)
    cfg.rewards.pull_settle = RewardTermCfg(func=settle_cost, weight=-1.)
    contract['standing_sample_fraction'] = cfg.commands.base_velocity.rel_standing_envs
    contract['recovery_step'] = dict(pose_deadband_rad=.05, nominal_link_width_m=.251803,
        stance_relaxation='strong standing pulse and 0.30s grace, then restore over 0.50s',
        general_velocity_kicks='all commands' if standing_velocity_kick else '76600 on nonzero commands')
    contract['pull_recovery'] = dict(standing_probability=contract['standing_sample_fraction'], walking_probability=1-contract['standing_sample_fraction'],
        command_sampler='native 76600 UniformVelocityCommand', exact_zero_only=True,
        exposure='one sustained force maximum per zero-command segment',
        group_probabilities_stand_clean_light_strong=[.25,.25,.50],
        walking_disturbance='76600 interval velocity kick',
        light_weight_fraction=[.04,.09], strong_stand_weight_fraction=[.14,.24],
        light_duration_s=[.15,.35],
        strong_duration_s=[.65,1.15], direction='uniform horizontal at base COM, fixed during pulse',
        pull_onset_after_resample_s=[1.0,2.0], walking_objective='original command tracking',
        unload_fraction=.08, opposite_load_fraction=.45, min_air_steps=2, catch_distance_m=.03,
        touchdown_fraction=.20, touchdown_samples=3, release_assessment_s=3.0,
        actor_inputs_unchanged=True)
    if standing_velocity_kick:
        contract['pull_recovery']['standing_velocity_kick'] = dict(
            interval_s=cfg.events.push_robot.interval_range_s,
            velocity_range_mps=cfg.events.push_robot.params['velocity_range'],
            independent_of_sustained_pull=True)


def buffers(env):
    s = recovery_step.state(env)
    if 'ticks' not in s:
        z = torch.zeros(env.num_envs, device=env.device)
        s.update(counter=z.long()-1, ticks=z.long(), onset=z.long(), end=z.long(), kind=z.long(),
                 direction=z.new_zeros(env.num_envs,2), fraction=z.clone(),
                 anchor=z.new_zeros(env.num_envs,2,2), lift=z.new_zeros(env.num_envs,2,2),
                 air=z.new_zeros(env.num_envs,2,dtype=torch.long), valid=z.new_zeros(env.num_envs,2,dtype=torch.bool),
                 loads=z.new_zeros(env.num_envs,2,dtype=torch.long), credited=z.new_zeros(env.num_envs,2,dtype=torch.bool),
                 progress=z.clone(), landing_count=z.clone(), issued=z.bool())
    return s


def sole_xy(env,s):
    data=env.scene['robot'].data
    feet=s['feet']
    q=data.body_link_quat_w[:,feet]
    center=q.new_tensor([.0565,0.,-.015]).expand(*q.shape[:-1],3)
    return (data.body_link_pos_w[:,feet]+quat_apply(q,center))[:,:,:2]


def apply_pull(env, env_ids):
    s=buffers(env)
    c=env.command_manager.get_term('base_velocity')
    stand = zero_command(c.command)
    fresh=(c.command_counter != s['counter']) | (env.episode_length_buf==0) | (s['standing'] != stand)
    s['kind'][fresh] = 0
    s['ticks'][fresh] = 0
    ids = (fresh & stand).nonzero().flatten()
    u=torch.rand((len(ids),5),device=env.device)
    kind = (u[:,0] >= .25).long() + (u[:,0] >= .50).long()
    s['kind'][ids]=kind
    strong=kind==2
    magnitude = .14 + .10*u[:,1]
    s['fraction'][ids]=torch.where(strong,magnitude,.04+.05*u[:,1])
    theta=2*math.pi*u[:,2]
    s['direction'][ids]=torch.stack((theta.cos(),theta.sin()),1)
    s['onset'][ids]=((1.+u[:,3])/env.step_dt).round().long()
    duration=torch.where(strong,.65+.50*u[:,4],.15+.20*u[:,4])
    s['end'][ids]=s['onset'][ids]+(duration/env.step_dt).round().long()
    s['counter'].copy_(c.command_counter)
    s['standing']=stand
    elapsed=s['ticks']
    active=stand & (s['kind']>0)&(elapsed>=s['onset'])&(elapsed<s['end'])
    start=fresh | (elapsed==s['onset'])
    s['issued'] = (s['issued'] | active) & (~fresh)
    feet=sole_xy(env,s)
    s['anchor'][start]=feet[start]
    s['lift'][start]=feet[start]
    for key in ('air','loads','valid','credited','progress'):
        s[key][start]=0
    s['age_release']=(elapsed-s['end'])*env.step_dt
    hard_stand=stand & (s['kind']==2) & s['issued']
    s['catch']=hard_stand & (s['age_release']<.30)
    s['relax']=hard_stand.float()*(1.-(s['age_release']-.30)/.50).clamp(0,1)
    s['post']=stand & s['issued'] & (s['age_release']>=0) & (s['age_release']<3.)
    s['force'][:,0,:2]=s['direction']*(active*s['fraction']*s['weight'])[:,None]
    env.scene['robot'].permanent_wrench_composer.set_forces_and_torques(forces=s['force'],body_ids=s['base'],is_global=True)
    metrics = c.metrics
    if 'stand_seconds' not in metrics:
        for name in ('stand_seconds', 'walk_seconds', 'standing_force_seconds', 'walking_force_seconds',
                     'walking_velocity_kicks', 'qualified_standing_landings'):
            metrics[name] = torch.zeros_like(s['weight'])
    force_applied = s['force'][:, 0, :2].ne(0).any(dim=1)
    metrics['stand_seconds'] += stand * env.step_dt
    metrics['walk_seconds'] += (~stand) * env.step_dt
    metrics['standing_force_seconds'] += (stand & force_applied) * env.step_dt
    metrics['walking_force_seconds'] += ((~stand) & force_applied) * env.step_dt
    metrics['qualified_standing_landings'] += s['landing_count'] * (~fresh)
    s['ticks']+=1


def step_reward(env):
    s=buffers(env)
    if 'catch' not in s:
        return torch.zeros_like(s['weight'])
    data=env.scene['robot'].data
    load=env.scene['contact_forces'].data.net_forces_w[:,s['contact_ids'],2].clamp_min(0)/s['weight'][:,None]
    catch = s['catch'] & zero_command(env.command_manager.get_command('base_velocity'))
    catch &= data.projected_gravity_b[:,2] < -math.cos(math.radians(22.))
    xy=sole_xy(env,s)
    other=load.flip(1)
    unloading=(load<.08) & (other>.45) & catch[:,None]
    start=unloading & (s['air']==0)
    s['lift']=torch.where(start[:,:,None], xy, s['lift'])
    s['air']=torch.where(unloading,s['air']+1,0)
    s['valid']=(s['valid'] | (s['air']>=2)) & catch[:,None]
    s['loads']=torch.where((load>.20) & s['valid'],s['loads']+1,0)
    travel=((xy-s['lift'])*s['direction'][:,None]).sum(-1)
    from_start=((xy-s['anchor'])*s['direction'][:,None]).sum(-1)
    landed=(s['loads']>=3)
    good=landed & (travel>=.03) & (from_start>=.03) & ~s['credited']
    # One first and at most one opposite-foot credit per pulse. A drag, pivot
    # or bilateral jump cannot start the unload/reload sequence.
    n_before=s['credited'].sum(1)
    s['credited'] |= good
    s['landing_count']=good.sum(1)
    s['valid'] &= ~landed
    # Bounded progress for unilateral weight transfer, paid only on improvement.
    quality=((other-.45)/.35).clamp(0,1)*((.45-load)/.37).clamp(0,1)
    progress=torch.maximum(s['progress'], quality.amax(1)*catch)
    delta=progress-s['progress']
    s['progress']=progress
    event=torch.where(n_before==0,.50,.25)*good.any(1)
    return (.12*delta + event)/env.step_dt


def settle_cost(env):
    s=buffers(env)
    if 'post' not in s:
        return torch.zeros_like(s['weight'])
    data=env.scene['robot'].data
    q=(data.joint_pos-data.default_joint_pos).square().mean(1).sqrt()
    pitch_roll=data.projected_gravity_b[:,:2].norm(dim=1)
    speed=data.root_lin_vel_w[:,:2].norm(dim=1)
    load=env.scene['contact_forces'].data.net_forces_w[:,s['contact_ids'],2]/s['weight'][:,None]
    xy=data.body_link_pos_w[:,s['feet'][1],:2]-data.body_link_pos_w[:,s['feet'][0],:2]
    heading=data.heading_w
    fore=xy[:,0]*heading.cos()+xy[:,1]*heading.sin()
    width=-xy[:,0]*heading.sin()+xy[:,1]*heading.cos()
    form=(fore.abs()/.06 + (width-.251803).abs()/.06).clamp_max(3.)
    ramp=(s['age_release']/.60).clamp(0,1)
    post = s['post'] & zero_command(env.command_manager.get_command('base_velocity'))
    return post*ramp*(.35*(q/.15).clamp_max(3.)+.25*form+
                           .25*(speed/.15).clamp_max(3.)+.20*(pitch_roll/.12).clamp_max(3.)+
                           .15*(load.amin(1)<.15))
