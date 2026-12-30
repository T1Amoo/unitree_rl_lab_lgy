"""Fit 12 joints in parallel with the unmodified official PaceDCMotor.

Six independent records per joint. The seventh is opened only after all fits
are frozen. No ROS or hardware operations; existing identification is preserved.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196_pace'))
from fit_batch_data import load_recordings,pack_recordings
from protocol import NAMES
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--population',type=int,default=32)
p.add_argument('--iterations',type=int,default=40)
p.add_argument('--self-check',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
manifest=json.loads(a.manifest.read_text());contract=manifest['contract']
for relative,expected in contract['hashes'].items():
    if relative.endswith('.usd') and hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
        raise ValueError('Robot asset changed')
records=[item for n in NAMES for item in load_recordings(a.manifest,n,'fit',contract)]
app=AppLauncher(a).app
import torch
import cmaes
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import ArticulationCfg
from pxr import Usd,UsdPhysics
from pace_sim2real import PaceCfg,PaceSim2realEnvCfg,PaceSim2realSceneCfg
from pace_sim2real.utils import PaceDCMotor
from unitree_rl_lab.tasks.locomotion.robots.w1196_v5.body_env_cfg import official_actuators
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_CFG
torch.set_num_threads(1)


def save(name,value):
    path=a.output/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    a.output.mkdir(parents=True,exist_ok=False)
    population=a.population;num_envs=12*6*population
    robot=W1196_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot';robot.articulation_root_prim_path='/base'
    robot.actuators=official_actuators(max_delay=6)
    @sim_utils.clone
    def spawn(prim_path,spawn_cfg,translation=None,orientation=None):
        prim=sim_utils.spawn_from_usd(prim_path,spawn_cfg,translation=translation,orientation=orientation)
        stage=prim.GetStage();base_path=prim.GetPath().AppendPath('base/base');base=stage.GetPrimAtPath(base_path)
        assert base.HasAPI(UsdPhysics.RigidBodyAPI)
        for item in Usd.PrimRange(prim):
            if item!=base and item.HasAPI(UsdPhysics.ArticulationRootAPI):item.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(base)
        sim_utils.modify_articulation_root_properties(str(base_path),spawn_cfg.articulation_props.replace(fix_root_link=True),stage)
        return prim
    robot.spawn.func=spawn
    robot.init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,1.2),
        joint_pos={'joint_'+n:float(v) for n,v in zip(NAMES,contract['default_joint_pos'])},joint_vel={'.*':0.})
    scene=PaceSim2realSceneCfg(robot=robot,num_envs=num_envs,env_spacing=2.5)
    scene.sky_light.spawn=sim_utils.DomeLightCfg(intensity=500.)
    pace=PaceCfg(robot_name='w1196_v5_official',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=torch.zeros(49,2))
    cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace)
    cfg.scene.robot.spawn.articulation_props.fix_root_link=None
    cfg.seed=42;cfg.sim.dt=.005;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=100000
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        art=env.scene['robot'];device=env.device
        assert art.is_fixed_base and all(type(x) is PaceDCMotor and not x.is_implicit_model for x in art.actuators.values())
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=device)
        rows=torch.arange(num_envs,device=device)
        clip=torch.arange(72,device=device).repeat_interleave(population)
        active=(clip//6).long()
        nominal=torch.tensor(np.column_stack((contract['armature'],contract['viscous_friction'],contract['friction'],np.zeros(12))),dtype=torch.float32,device=device)
        pack=pack_recordings(records,device,300 if a.self_check else None)
        base_arm=torch.tensor(contract['armature'],device=device).repeat(num_envs,1)
        base_vis=torch.tensor(contract['viscous_friction'],device=device).repeat(num_envs,1)
        base_fric=torch.tensor(contract['friction'],device=device).repeat(num_envs,1)

        @torch.inference_mode()
        def replay(candidates,packed,combined=False,capture=False):
            assert candidates.shape==(12,population,4)
            expanded=candidates[:,None].expand(12,6,population,4).reshape(num_envs,4)
            arm=base_arm.clone();vis=base_vis.clone();fric=base_fric.clone()
            lag=torch.zeros(num_envs,12,dtype=torch.long,device=device)
            if combined:
                assert torch.all(candidates==candidates[:,:1])
                arm[:]=candidates[:,0,0];vis[:]=candidates[:,0,1];fric[:]=candidates[:,0,2]
                lag[:]=candidates[:,0,3].round().long()
            else:
                arm[rows,active]=expanded[:,0];vis[rows,active]=expanded[:,1];fric[rows,active]=expanded[:,2]
                lag[rows,active]=expanded[:,3].round().long()
            env.reset()
            pose=torch.cat((env.scene.env_origins+torch.tensor([0.,0.,1.2],device=device),packed['quaternion'][clip]),1)
            art.write_root_pose_to_sim(pose,env_ids=rows)
            art.write_joint_armature_to_sim(arm,joint_ids=ids,env_ids=rows)
            art.write_joint_viscous_friction_coefficient_to_sim(vis,joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids,env_ids=rows)
            art.write_joint_friction_coefficient_to_sim(fric,joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(fric,joint_ids=ids,env_ids=rows)
            initial=packed['initial'][clip]
            art.write_joint_state_to_sim(initial,packed['velocity'][clip],joint_ids=ids,env_ids=rows)
            art.set_joint_position_target(initial,joint_ids=ids)
            art.set_joint_velocity_target(torch.zeros_like(initial),joint_ids=ids)
            art.set_joint_effort_target(torch.zeros_like(initial),joint_ids=ids)
            env.scene.write_data_to_sim()
            for j,name in enumerate(NAMES):
                motor=art.actuators[name]
                motor.update_time_lags(lag[:,j].to(torch.int32));motor.reset(rows)
            torch.testing.assert_close(art.root_physx_view.get_dof_armatures().to(device)[:,ids],arm)
            lengths=torch.tensor(packed['lengths'],device=device)[clip]
            steps=packed['target'].shape[1];loss=torch.zeros(num_envs,device=device)
            history=torch.empty(num_envs,steps,device=device) if capture else None
            actions=torch.zeros(num_envs,12,device=device)
            for k in range(steps):
                q=art.data.joint_pos[rows,ids[active]]
                real=packed['measured'][clip,k,active]
                loss+=(q-real).square()*(k<lengths)
                if capture:history[:,k]=q
                actions[:,ids]=packed['target'][clip,torch.minimum(torch.full_like(lengths,k),lengths-1)]
                _,_,terminated,truncated,_=env.step(actions)
                if k%500==0 and (terminated.any() or truncated.any()):raise ValueError('Unexpected reset')
            pose_read=art.root_physx_view.get_root_transforms()
            torch.testing.assert_close(pose_read[:,:3],pose[:,:3],atol=2e-4,rtol=0)
            if not torch.isfinite(loss).all():raise ValueError('Nonfinite replay')
            per=(loss/lengths).reshape(12,6,population)
            return per.mean(1),per,history

        lower=np.tile([1e-5,0.,0.,0.],(12,1));upper=np.tile([.2,3.,2.,6.],(12,1))
        upper[[5,11],0]=.02
        save('contract.json',dict(model_type='official_pace_dc_v0.2.0',delay_mode='command',dt=.005,
            joint_names=NAMES,population=population,iterations=a.iterations,num_envs=num_envs,
            bounds_lower=lower.tolist(),bounds_upper=upper.tolist(),contract=contract,
            manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
            official_module=PaceDCMotor.__module__,
            official_actuator_sha256=hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest(),
            encoder_zero_bias=False,hardware_modified=False))
        initial=nominal[:,None,:].repeat(1,population,1)
        if a.self_check:
            initial[:,1,0]=.01;initial[:,1,1]=.7;initial[:,1,2]=.2;initial[:,1,3]=3
            _,_,q1=replay(initial,pack,capture=True);_,_,q2=replay(initial,pack,capture=True)
            assert torch.isfinite(q1).all();error=float((q1-q2).abs().max());assert error<1e-5
            q=q1.reshape(12,6,population,-1)
            discrimination=(q[:,:,0]-q[:,:,1]).square().mean((1,2)).sqrt()
            assert bool((discrimination>1e-6).all())
            save('self_check.json',dict(passed=True,max_repeat_error_rad=error,candidate_discrimination_rad=discrimination.cpu().tolist(),official_actuator=True))
            return
        before,_,_=replay(initial,pack)
        best=nominal.clone();best_scores=before[:,0].clone();history=[]
        optimizers=[cmaes.CMA(mean=np.clip(2*(nominal[j].cpu().numpy()-lower[j])/(upper[j]-lower[j])-1,-.8,.8),
            sigma=.5,bounds=np.tile([-1.,1.],(4,1)),seed=42+j,population_size=population) for j in range(12)]
        started=time.time()
        for iteration in range(a.iterations):
            normalized=np.array([[opt.ask() for _ in range(population)] for opt in optimizers])
            values=(normalized+1)/2*(upper-lower)[:,None,:]+lower[:,None,:]
            candidates=torch.tensor(values,dtype=torch.float32,device=device)
            scores,per,_=replay(candidates,pack)
            minimum,ix=scores.min(1);improved=minimum<best_scores
            best[improved]=candidates[torch.arange(12,device=device),ix][improved];best_scores=torch.minimum(best_scores,minimum)
            for j,opt in enumerate(optimizers):opt.tell([(normalized[j,k],float(scores[j,k])) for k in range(population)])
            progress=dict(iteration=iteration+1,iterations=a.iterations,best_rmse_rad=best_scores.sqrt().cpu().tolist(),elapsed_s=time.time()-started)
            history.append(progress);save('progress.json',progress);save('history.json',history)
            save('best_fit_only.json',dict(parameters=best.cpu().tolist(),scores=best_scores.cpu().tolist()))
            print('[official PACE fit]',json.dumps(progress),flush=True)
        joints={}
        for j,name in enumerate(NAMES):
            v=best[j].cpu().tolist();delay=int(round(v[3]))
            joints[name]=dict(armature=v[0],viscous_friction=v[1],static_dynamic_friction=v[2],
                command_delay_steps=delay,command_delay_seconds=delay*.005,encoder_bias=0.)
        params=dict(model_type='official_pace_dc_v0.2.0',dt=.005,delay_mode='command',encoder_zero_bias=False,joints=joints,
            official_actuator_sha256=hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest(),
            fixed_pd=True,effort_velocity_limits='same numeric contract; DC envelope introduced',
            holdout_used_for_parameter_selection=False,manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest())
        save('pace_parameters.json',params);frozen=hashlib.sha256((a.output/'pace_parameters.json').read_bytes()).hexdigest()
        # Only now open the independent seventh group; repeat per clip to reuse the verified layout.
        holdout=[item for name in NAMES for item in load_recordings(a.manifest,name,'validation',contract)*6]
        hp=pack_recordings(holdout,device)
        baseline,_,_=replay(initial,hp)
        frozen_candidates=best[:,None,:].repeat(1,population,1)
        single,_,_=replay(frozen_candidates,hp)
        combined,_,_=replay(frozen_candidates,hp,combined=True)
        assert hashlib.sha256((a.output/'pace_parameters.json').read_bytes()).hexdigest()==frozen
        vals=[dict(joint=n,baseline_rmse_rad=float(baseline[j,0].sqrt()),single_rmse_rad=float(single[j,0].sqrt()),
                   combined_rmse_rad=float(combined[j,0].sqrt()),quality=holdout[j*6][1]['quality']) for j,n in enumerate(NAMES)]
        validation=dict(passed=bool(torch.isfinite(combined).all()),passed_scope='official actuator finite replay; inspect measured holdout metrics separately',
            diagnostic_only=False,joints=NAMES,parameters_sha256=frozen,records=vals,
            baseline_aggregate_rmse_rad=float(baseline[:,0].mean().sqrt()),combined_aggregate_rmse_rad=float(combined[:,0].mean().sqrt()),
            all_joints_improved=bool((combined[:,0]<baseline[:,0]).all()),holdout_used_for_parameter_selection=False)
        # Poor measured replay must not silently start an expensive training run.
        validation['passed'] &= validation['combined_aggregate_rmse_rad'] < validation['baseline_aggregate_rmse_rad']
        save('validation.json',validation)
        if not validation['passed']:raise ValueError('Combined held-out replay did not improve official nominal baseline')
        save('completed.json',dict(passed=True,parameters_sha256=frozen,iterations=a.iterations))
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        if a.output.exists():save('failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
