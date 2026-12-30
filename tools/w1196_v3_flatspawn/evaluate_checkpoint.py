"""Read-only policy diagnosis: distinguish survival, stillness and traversal, with/without noise."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--iteration',type=int,default=2800)
p.add_argument('--num-envs',type=int,default=128)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
app=AppLauncher(a).app

import torch
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn.body_env_cfg import W1196V3FlatSpawnEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn.agents import W1196V3FlatSpawnPPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn import mdp


@torch.inference_mode()
def main():
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(1)
    cfg=W1196V3FlatSpawnEnvCfg();cfg.scene.num_envs=a.num_envs
    cfg.scene.terrain.terrain_generator.num_cols=4
    cfg.sim.device=a.device;cfg.seed=42
    env=gym.make('Unitree-W1196-Velocity-V3-FlatSpawn',cfg=cfg).unwrapped
    try:
        agent=W1196V3FlatSpawnPPORunnerCfg();agent.device=a.device
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=a.device)
        runner.load(str(a.checkpoint),load_optimizer=False,map_location=a.device)
        deterministic=runner.get_inference_policy()
        policy=runner.alg.policy
        ids=torch.arange(a.num_envs,device=env.device)
        course=mdp.course_mask(env)
        stand=(~course)&(ids%2==0)
        groups={'permanent_stand':stand,'mixed':(~course)&~stand,'course':course}
        robot=env.scene['robot'];sensor=env.scene['contact_forces']
        feet=robot.find_bodies(['Link_R6','Link_L6'])[0]
        feet_contact=sensor.find_bodies(['Link_R6','Link_L6'])[0]
        terms=env.observation_manager._group_obs_term_cfgs['policy']
        noises=[term.noise for term in terms]
        results=[]
        for name,noisy_obs,noisy_action in [('deterministic_clean',False,False),
                                           ('deterministic_training_obs',True,False),
                                           ('stochastic_training',True,True)]:
            for term,noise in zip(terms,noises):term.noise=noise if noisy_obs else None
            env.common_step_counter=a.iteration*24
            env.scene.terrain.terrain_levels.zero_()
            env.scene.terrain.env_origins[:]=env.scene.terrain.terrain_origins[0,env.scene.terrain.terrain_types]
            if hasattr(env,'_stand_recent_pass'):env._stand_recent_pass.zero_()
            env.reset(seed=20261105)
            obs=wrapped.get_observations()
            initial=robot.data.root_pos_w.clone()
            active=torch.ones(a.num_envs,device=env.device,dtype=torch.bool)
            streak=torch.zeros(a.num_envs,device=env.device);longest=streak.clone()
            survived=streak.clone();end_delta=torch.zeros(a.num_envs,3,device=env.device)
            termination_counts={g:{k:0 for k in env.termination_manager.active_terms} for g in groups}
            samples={g:[] for g in groups}
            condition_counts={g:{} for g in groups}
            count={g:0 for g in groups}
            for step in range(1500):
                r=robot.data;c=env.command_manager.get_command('base_velocity')
                contact=((sensor.data.net_forces_w[:,feet_contact].norm(dim=-1)>5.)
                         &(sensor.data.current_contact_time[:,feet_contact]>.08)).all(1)
                height=r.root_pos_w[:,2]-r.body_pos_w[:,feet,2].mean(1)+.015
                lin=r.root_lin_vel_b.norm(dim=1);ang=r.root_ang_vel_b.norm(dim=1)
                joint=r.joint_vel.square().mean(1).sqrt()
                criteria={'zero_command':c.norm(dim=1)<1e-6,'linear_quiet':lin<.08,
                          'angular_quiet':ang<.25,'joint_quiet':joint<.5,
                          'upright':r.projected_gravity_b[:,2]<-.98,
                          'height':(height>.48)&(height<.56),'double_support':contact}
                quiet=torch.stack(list(criteria.values())).all(0)
                streak=torch.where(quiet&active,streak+env.step_dt,0.)
                longest=torch.maximum(longest,streak)
                end_delta[active]=r.root_pos_w[active]-initial[active]
                survived[active]+=env.step_dt
                if step>=100:
                    values=torch.stack([lin,ang,joint,height,c[:,0],r.root_lin_vel_b[:,0],
                                        (c[:,:2]-r.root_lin_vel_b[:,:2]).norm(dim=1),
                                        (c[:,2]-r.root_ang_vel_b[:,2]).abs()],dim=1)
                    for g,mask in groups.items():
                        selected=mask&active;n=int(selected.sum())
                        count[g]+=n
                        if n:samples[g].append(values[selected].clone())
                        for key,value in criteria.items():
                            condition_counts[g][key]=condition_counts[g].get(key,0)+int((value&selected).sum())
                actions=policy.act(obs) if noisy_action else deterministic(obs)
                obs,reward,done,extras=wrapped.step(actions)
                if not torch.isfinite(actions).all() or not torch.isfinite(reward).all():raise ValueError('Nonfinite evaluation')
                ended=done.bool()&active
                for g,mask in groups.items():
                    for term in termination_counts[g]:
                        termination_counts[g][term]+=int((env.termination_manager.get_term(term)&ended&mask).sum())
                active&=~done.bool()
            report={'mode':name,'num_envs':a.num_envs,'duration_s':30.,'first_episode_only':True,'groups':{}}
            names=['linear_speed','angular_speed','joint_velocity_rms','support_height','command_vx','actual_vx','tracking_xy_error','tracking_yaw_error']
            for g,mask in groups.items():
                v=torch.cat(samples[g])
                report['groups'][g]={'count':int(mask.sum()),'termination_counts':termination_counts[g],
                    'mean_episode_duration_s':float(survived[mask].mean()),
                    'still_3s_fraction':float((longest[mask]>=3.).float().mean()),
                    'mean_longest_still_s':float(longest[mask].mean()),
                    'max_longest_still_s':float(longest[mask].max()),
                    'mean_end_displacement_m':float(end_delta[mask,:2].norm(dim=1).mean()),
                    'conditions_fraction':{k:value/max(count[g],1) for k,value in condition_counts[g].items()},
                    'mean':dict(zip(names,v.mean(0).cpu().tolist())),
                    'p95':dict(zip(names,torch.quantile(v,.95,dim=0).cpu().tolist()))}
            results.append(report)
            print('[EVALUATION] '+json.dumps(report),flush=True)
        result={'checkpoint':str(a.checkpoint),'sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                'iteration':a.iteration,'policy_std':policy.std.cpu().tolist(),'results':results,
                'scope':'local Isaac simulation only; cloud trainer and all actuator parameters unchanged'}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
