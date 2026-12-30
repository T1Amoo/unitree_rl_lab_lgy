"""Single-policy V8 standing recovery. Simulator balance estimates shape rewards only."""
import math

import torch
from isaaclab.envs.mdp.events import push_by_setting_velocity
from isaaclab.managers import EventTermCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import mdp
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.gait import command_is_moving


def configure(cfg):
    dt = cfg.sim.dt * cfg.decimation
    cfg.events.standing_push = EventTermCfg(func=update, mode='interval',
        interval_range_s=(dt, dt), is_global_time=True)
    cfg.events.push_robot.func = general_push
    cfg.rewards.standing_joint_pos.func = pose_cost
    cfg.rewards.standing_joint_pos.params = {'deadband': 0.05}
    cfg.rewards.feet_x_distance.func = fore_aft_spacing
    cfg.rewards.feet_y_distance.func = lateral_spacing
    return dict(pose_deadband_rad=.05, capture_margin_full_relax_m=-.015,
                capture_margin_start_relax_m=.02, quiet_hold_s=.5, restore_s=.5,
                minimum_signed_width_m=.10, stand_bout_fractions=dict(unforced=1/3, light=1/3,
                critical_force=1/4, velocity_kick=1/12), light_weight_fraction=[.04,.10],
                critical_weight_fraction=[.14,.20], pulse_duration_s=.20,
                critical_force_backward_probability=.5, deployment_inputs_changed=False)


def state(env):
    if hasattr(env, '_v8_balance'):
        return env._v8_balance
    robot = env.scene['robot']
    sensor = env.scene['contact_forces']
    names = ['Link_R6', 'Link_L6']
    feet = robot.find_bodies(names, preserve_order=True)[0]
    contact_ids = sensor.find_bodies(names, preserve_order=True)[0]
    assert len(feet) == len(contact_ids) == 2
    mass = robot.root_physx_view.get_masses().to(env.device)
    zero = torch.zeros(env.num_envs, device=env.device)
    angles = torch.arange(8, device=env.device) * (math.pi / 4)
    # Inset rounded W1196 sole outline in each Link_6 frame, derived from w1196.xml.
    outline = [(-.038,-.010),(-.020,-.038),(.130,-.038),(.151,-.010),
               (.151,.010),(.130,.038),(-.020,.038),(-.038,.010)]
    sole = zero.new_tensor([(x,y,-.015) for x,y in outline])
    env._v8_balance = dict(feet=feet, contact_ids=contact_ids, mass=mass / mass.sum(1, keepdim=True),
        weight=mass.sum(1)*abs(env.cfg.sim.gravity[2]), base=robot.find_bodies('base')[0], sole=sole,
        normals=torch.stack((angles.cos(), angles.sin()),1), relax=zero.clone(), quiet=zero.clone(),
        standing=zero.bool(), group=zero.long(), wait=zero.long(), pulse=zero.long(),
        force=zero.new_zeros((env.num_envs,1,3)))
    return env._v8_balance


def balance(env, s):
    data = env.scene['robot'].data
    feet = s['feet']
    quat = data.body_link_quat_w[:,feet,None,:].expand(-1,-1,len(s['sole']),-1)
    offsets = s['sole'].expand(env.num_envs,2,-1,-1)
    corners = data.body_link_pos_w[:,feet,None,:] + quat_apply(quat, offsets)
    load = env.scene['contact_forces'].data.net_forces_w[:,s['contact_ids'],2] > 5.
    # On a pitching foot, use the low side of the sole as the support boundary.
    z = corners[...,2]
    active = (z <= z.amin(2,keepdim=True)+.012) & load[:,:,None]
    com = (s['mass'][:,:,None]*data.body_com_pos_w).sum(1)
    vel = (s['mass'][:,:,None]*data.body_com_lin_vel_w).sum(1)
    floor = z.amin(dim=(1,2))
    height = (com[:,2]-floor).clamp_min(.12)
    capture = com[:,:2] + vel[:,:2]*(height/abs(env.cfg.sim.gravity[2])).sqrt()[:,None]
    extent = (corners[...,:2]-capture[:,None,None,:]) @ s['normals'].T
    margin = extent.masked_fill(~active[:,:,:,None], -1.).amax(dim=(1,2)).amin(dim=1)
    speed = torch.linalg.vector_norm(vel[:,:2],dim=1)
    tilt = torch.acos((-data.projected_gravity_b[:,2]).clamp(-1,1))
    spin = torch.linalg.vector_norm(data.root_ang_vel_b[:,:2],dim=1)
    risk = ((.020-margin)/.035).clamp(0,1)
    motion = torch.maximum((speed-.045)/.065, torch.maximum((spin-.15)/.5, (tilt-.045)/.065))
    quiet = (speed<.10) & (tilt<math.radians(5)) & (spin<.35) & load.all(1)
    return risk*motion.clamp(0,1), quiet


def update(env, env_ids):
    s = state(env)
    standing = ~command_is_moving(env,.05)
    entering = standing & (~s['standing'] | (env.episode_length_buf==0))
    new = entering.nonzero().flatten()
    u = torch.rand(len(new),device=env.device)
    # Group 0 is a genuinely unforced standing bout, 1 light, 2 near-threshold, 3 velocity kick.
    s['group'][new] = (u>=1/3).long()+(u>=2/3).long()+(u>=11/12).long()
    dt = env.step_dt
    s['wait'][new] = torch.randint(round(1/dt),round(2/dt)+1,(len(new),),device=env.device)
    reset = ~standing | entering
    s['pulse'][reset] = 0
    s['quiet'][reset] = 0
    s['relax'][reset] = 0
    risk, quiet = balance(env,s)
    s['quiet'] = torch.where(quiet & standing, s['quiet']+dt, 0.)
    previous = torch.where(s['quiet']>=.5,(s['relax']-dt/.5).clamp_min(0),s['relax'])
    s['relax'] = torch.where(standing,torch.maximum(previous,risk),0.)
    s['standing'] = standing
    start = (standing & (s['wait']<=0) & ((s['group']==1)|(s['group']==2))).nonzero().flatten()
    critical = s['group'][start]==2
    u = torch.rand(len(start),device=env.device)
    fraction = torch.where(critical,.14+.06*u,.04+.06*u)
    angle = torch.rand_like(u)*(2*math.pi)
    angle = torch.where(critical & (torch.rand_like(u)<.5), math.pi, angle)
    q = env.scene['robot'].data.root_link_quat_w[start]
    heading = torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
    angle += heading
    s['force'][start,0,:2] = torch.stack((angle.cos(),angle.sin()),1)*(fraction*s['weight'][start])[:,None]
    s['wait'][start] = torch.randint(round(2/dt),round(4/dt)+1,(len(start),),device=env.device)
    s['pulse'][start] = round(.20/dt)
    forces = torch.where((standing & (s['pulse']>0))[:,None,None],s['force'],0.)
    env.scene['robot'].permanent_wrench_composer.set_forces_and_torques(forces=forces,body_ids=s['base'],is_global=True)
    s['wait'].sub_(1).clamp_min_(0)
    s['pulse'].sub_(1).clamp_min_(0)


def general_push(env, env_ids, velocity_range):
    s = state(env)
    moving = command_is_moving(env,.05)
    ids = env_ids[moving[env_ids] | (s['standing'][env_ids] & (s['group'][env_ids]==3))]
    if ids.numel():
        push_by_setting_velocity(env,ids,velocity_range)


def pose_cost(env, deadband):
    data = env.scene['robot'].data
    deviation = ((data.joint_pos-data.default_joint_pos).abs()-deadband).clamp_min(0).sum(1)
    return deviation * (~command_is_moving(env,.05)) * (1-state(env)['relax'])


def fore_aft_spacing(env, asset_cfg):
    base = mdp.feet_x_distance(env, asset_cfg)
    relax = state(env)['relax'] * (~command_is_moving(env,.05))
    return base*(1-relax)


def lateral_spacing(env, asset_cfg, threshold):
    base = mdp.feet_y_distance(env, asset_cfg, threshold)
    s = state(env)
    data = env.scene['robot'].data
    right,left = s['feet']
    width = quat_apply_inverse(data.root_link_quat_w,data.body_link_pos_w[:,left]-data.body_link_pos_w[:,right])[:,1]
    relax = s['relax'] * (~command_is_moving(env,.05))
    return base*(1-relax) + (.10-width).clamp_min(0)*relax
