"""Read-only fixed-command evaluation of traversal versus surviving in place."""
import argparse
from pathlib import Path
import sys,json,hashlib
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--reference',type=Path,required=True)
p.add_argument('--parameters',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=120)
p.add_argument('--cardinal-audit',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
app=AppLauncher(a).app
import torch,gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.math import quat_apply_inverse,yaw_quat
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.body_env_cfg import W1196V8EnvCfg,apply_pace
from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.agents import W1196V8PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import configure_randomization
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from w1196_v11.configuration import configure

@torch.inference_mode()
def main():
    assert not a.output.exists()
    torch.set_num_threads(1)
    cfg=W1196V8EnvCfg();configure_randomization(cfg,'colleague');apply_pace(cfg,a.parameters);configure(cfg)
    cfg.scene.num_envs=a.num_envs;cfg.sim.device=a.device;cfg.seed=42
    cfg.scene.sky_light.spawn.texture_file=None
    cfg.curriculum.terrain_levels=None;cfg.curriculum.lin_vel_cmd_levels=None;cfg.curriculum.ang_vel_cmd_levels=None
    cfg.commands.base_velocity.resampling_time_range=(1000.,1000.)
    cfg.commands.base_velocity.rel_standing_envs=0.;cfg.commands.base_velocity.heading_command=False
    cfg.commands.base_velocity.debug_vis=False
    for group in ('pose_range','velocity_range'):
        cfg.events.reset_base.params[group]={k:(0.,0.) for k in cfg.events.reset_base.params[group]}
    cfg.episode_length_s=20.
    env=gym.make('Unitree-W1196-Velocity-V8-PACE-DC',cfg=cfg).unwrapped
    try:
        agent=W1196V8PPORunnerCfg();agent.device=a.device
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=a.device)
        ids=torch.arange(a.num_envs,device=env.device);speed=torch.where(ids%2==0,.3,.5)
        cases=['forward','backward','left','right']
        commands=torch.zeros(a.num_envs,3,device=env.device);commands[:,0]=speed
        if a.cardinal_audit:
            commands[:]=torch.tensor([[.3,0,0],[-.3,0,0],[0,.3,0],[0,-.3,0]],device=env.device)[ids%4]
        terrain=env.scene.terrain;types=terrain.terrain_types.clone()
        labels=['stairs','stairs_inverse','boxes','rough','slope','slope_inverse']
        proportions=torch.tensor([.2,.4,.6,.8,.9,1.],device=env.device)
        category=torch.searchsorted(proportions,types/cfg.scene.terrain.terrain_generator.num_cols+.001)
        robot=env.scene['robot'];results=[]
        for name,path in ([('v11',a.checkpoint)] if a.cardinal_audit else [('v11',a.checkpoint),('v8_49500',a.reference)]):
            runner.load(str(path),load_optimizer=False,map_location=a.device)
            policy=runner.get_inference_policy(device=a.device)
            obs,_=env.reset(seed=42)
            if a.cardinal_audit:
                pose=robot.data.root_state_w[:,:7].clone();pose[:,3:]=0
                pose[:,3]=torch.where(ids%8<4,1.,0.);pose[:,6]=torch.where(ids%8<4,0.,1.)
                robot.write_root_pose_to_sim(pose);env.sim.forward();env.scene.update(env.step_dt)
            term=env.command_manager.get_term('base_velocity')
            term.vel_command_b[:]=commands;term.is_standing_env.zero_()
            obs=env.observation_manager.compute()
            initial=robot.data.root_pos_w.clone();last=initial.clone()
            active=torch.ones(a.num_envs,dtype=torch.bool,device=env.device)
            samples=[];reward_samples=[];fail=torch.zeros_like(active);elapsed=torch.zeros(a.num_envs,device=env.device)
            for step in range(round(20/env.step_dt)):
                data=robot.data
                last[active]=data.root_pos_w[active]
                vel=quat_apply_inverse(yaw_quat(data.root_quat_w),data.root_lin_vel_w)
                if step>=100:
                    values=torch.stack([vel[:,0],vel[:,1],(vel[:,:2]-commands[:,:2]).square().sum(-1),
                        (vel[:,:2].norm(dim=1)<.05).float(),data.joint_vel.square().mean(1),
                        data.root_ang_vel_b[:,:2].square().sum(1)],-1)
                    samples.append(torch.where(active[:,None],values,float('nan')).cpu())
                    reward_samples.append(torch.where(active[:,None],env.reward_manager._step_reward,float('nan')).cpu())
                elapsed[active]+=env.step_dt
                actions=policy(obs)
                obs,_,terminated,truncated,_=env.step(actions.clamp(-agent.clip_actions,agent.clip_actions))
                assert torch.isfinite(actions).all()
                fail |= terminated&active
                active &= ~(terminated|truncated)
            values=torch.stack(samples);groups=[]
            for label,group in [('all',torch.ones_like(ids,dtype=torch.bool))]+[(label,category==i) for i,label in enumerate(labels)]:
                selections=[(str(target),torch.isclose(speed,torch.tensor(target,device=env.device))) for target in [.3,.5]]
                if a.cardinal_audit:selections=[(cases[i]+'_yaw'+str(yaw), (ids%4==i)&((ids%8<4) if yaw==0 else (ids%8>=4))) for i in range(4) for yaw in [0,180]]
                for target,select in selections:
                    mask=group&select;m=mask.cpu();z=values[:,m]
                    if not m.any():continue
                    avg=z.nanmean((0,1));dx=(last-initial)[mask]
                    groups.append(dict(terrain=label,case=target,command=commands[mask][0].tolist(),envs=int(mask.sum()),
                        failure_fraction=float(fail[mask].float().mean()),mean_duration_s=float(elapsed[mask].mean()),
                        actual_vx=float(avg[0]),actual_vy=float(avg[1]),xy_rmse=float(avg[2].sqrt()),
                        slow_state_fraction=float(avg[3]),joint_speed_rms=float(avg[4].sqrt()),tilt_omega_rms=float(avg[5].sqrt()),
                        mean_world_x_displacement=float(dx[:,0].mean()),mean_net_displacement=float(dx[:,:2].norm(dim=1).mean()),
                        reward_means=dict(zip(env.reward_manager.active_terms,torch.stack(reward_samples)[:,m].nanmean((0,1)).tolist()))))
            record=dict(policy=name,checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),groups=groups)
            results.append(record);print('MOTION_RESULT '+json.dumps(record),flush=True)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            a.output.write_text(json.dumps(dict(results=results,level=0,seconds=20,statistics_start_s=2,
                scope='IsaacLab fixed forward commands, first episode only, deterministic actions, training observation noise and domain randomization retained; zero root pose/velocity reset offsets; curriculum disabled for evaluation; trainer unchanged'),indent=2))
    finally:env.close()

if __name__=='__main__':
    try:main()
    finally:app.close()
