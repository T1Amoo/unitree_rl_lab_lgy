"""Fit four supplemented joints using official PaceDCMotor; holdout after freezing."""
import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from retest_data import ROOT, JOINTS, NAMES, load_records, balanced_scores, digest, write
from fit_batch_data import pack_recordings
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--previous',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--population',type=int,default=32)
p.add_argument('--iterations',type=int,default=40)
p.add_argument('--self-check',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
assert a.population>=2 and a.iterations>0
m=json.loads(a.manifest.read_text());contract=m['contract']
previous=json.loads(a.previous.read_text());assert previous['model_type']=='official_pace_dc_v0.2.0' and previous['delay_mode']=='command' and not previous['encoder_zero_bias']
records=[item for joint in JOINTS for item in load_records(a.manifest,joint,'fit')]
for relative,expected in contract['hashes'].items():
    if relative.endswith('.usd'):assert digest(ROOT/relative)==expected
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


def save(name,value):write(a.output/name,value)


def main():
    a.output.mkdir(parents=True,exist_ok=False)
    population=a.population;capacity=len(records);num_envs=capacity*population
    robot=W1196_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot';robot.articulation_root_prim_path='/base'
    robot.actuators=official_actuators(previous['joints'],max_delay=6)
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
    robot.init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,1.2),joint_pos={'joint_'+n:float(v) for n,v in zip(NAMES,contract['default_joint_pos'])},joint_vel={'.*':0.})
    scene=PaceSim2realSceneCfg(robot=robot,num_envs=num_envs,env_spacing=2.5)
    scene.sky_light.spawn=sim_utils.DomeLightCfg(intensity=500.)
    pace=PaceCfg(robot_name='w1196_retest_official',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=torch.zeros(49,2))
    cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace);cfg.scene.robot.spawn.articulation_props.fix_root_link=None
    cfg.seed=42;cfg.sim.dt=.005;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=100000
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        art=env.scene['robot'];dev=env.device
        assert art.is_fixed_base and all(type(x) is PaceDCMotor and not x.is_implicit_model for x in art.actuators.values())
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=dev)
        selected=torch.tensor([NAMES.index(n) for n in JOINTS],device=dev);rows=torch.arange(num_envs,device=dev)
        old=torch.tensor([[previous['joints'][n][k] for k in ('armature','viscous_friction','static_dynamic_friction','command_delay_steps')] for n in NAMES],device=dev)
        pack=pack_recordings(records,dev,300 if a.self_check else None)
        started=time.time()

        @torch.inference_mode()
        def replay(candidates,clips,packed,stage,combined=False,capture=False):
            assert candidates.shape==(4,population,4) and len(clips)<=capacity
            entries=[e for e,d in clips];count=len(clips)
            clip=torch.arange(capacity,device=dev).clamp_max(count-1).repeat_interleave(population)
            candidate=torch.arange(population,device=dev).repeat(capacity)
            active=torch.tensor([NAMES.index(e['joint']) for e in entries],device=dev)[clip]
            fit_id=torch.tensor([JOINTS.index(e['joint']) for e in entries],device=dev)[clip]
            pp=old[None].repeat(num_envs,1,1)
            if combined:
                assert torch.all(candidates==candidates[:,:1])
                pp[:,selected,:]=candidates[:,0,:]
            else:pp[rows,active,:]=candidates[fit_id,candidate]
            env.reset()
            pose=torch.cat((env.scene.env_origins+torch.tensor([0.,0.,1.2],device=dev),packed['quaternion'][clip]),1)
            art.write_root_pose_to_sim(pose,env_ids=rows)
            art.write_joint_armature_to_sim(pp[:,:,0],joint_ids=ids,env_ids=rows)
            art.write_joint_viscous_friction_coefficient_to_sim(pp[:,:,1],joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids,env_ids=rows)
            art.write_joint_friction_coefficient_to_sim(pp[:,:,2],joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(pp[:,:,2],joint_ids=ids,env_ids=rows)
            initial=packed['initial'][clip]
            art.write_joint_state_to_sim(initial,packed['velocity'][clip],joint_ids=ids,env_ids=rows)
            art.set_joint_position_target(initial,joint_ids=ids);art.set_joint_velocity_target(torch.zeros_like(initial),joint_ids=ids)
            art.set_joint_effort_target(torch.zeros_like(initial),joint_ids=ids);env.scene.write_data_to_sim()
            for j,n in enumerate(NAMES):
                motor=art.actuators[n];motor.update_time_lags(pp[:,j,3].round().to(torch.int32));motor.reset(rows)
            torch.testing.assert_close(art.root_physx_view.get_dof_armatures().to(dev)[:,ids],pp[:,:,0])
            lengths=torch.tensor(packed['lengths'],device=dev)[clip];steps=packed['target'].shape[1]
            loss=torch.zeros(num_envs,device=dev);actions=torch.zeros(num_envs,12,device=dev)
            history=torch.empty(count,steps,device=dev) if capture else None
            for k in range(steps):
                q=art.data.joint_pos[rows,ids[active]]
                loss+=(q-packed['measured'][clip,k,active]).square()*(k<lengths)
                if capture:history[:,k]=q.reshape(capacity,population)[:count,0]
                actions[:,ids]=packed['target'][clip,torch.minimum(torch.full_like(lengths,k),lengths-1)]
                _,_,terminated,truncated,_=env.step(actions)
                if k%1000==0:
                    if terminated.any() or truncated.any():raise ValueError('Unexpected reset')
                    save('replay_state.json',dict(stage=stage,step=k,steps=steps,elapsed_s=time.time()-started))
            torch.testing.assert_close(art.root_physx_view.get_root_transforms()[:,:3],pose[:,:3],atol=2e-4,rtol=0)
            if not torch.isfinite(loss).all():raise ValueError('Nonfinite replay')
            per=(loss/lengths).reshape(capacity,population)[:count]
            return balanced_scores(per,entries),per,history

        lower=np.tile([1e-5,0.,0.,0.],(4,1));upper=np.tile([.2,3.,2.,6.],(4,1));upper[[1,3],0]=.02
        initial=old[selected,None,:].repeat(1,population,1)
        actuator_hash=digest(Path(inspect.getfile(PaceDCMotor)))
        save('contract.json',dict(model_type='official_pace_dc_v0.2.0',delay_mode='command',dt=.005,
             joint_order=JOINTS,fit_records=capacity,population=population,num_envs=num_envs,iterations=a.iterations,
             lower=lower.tolist(),upper=upper.tolist(),weighting=m['weighting'],contract=contract,
             manifest_sha256=digest(a.manifest),previous_parameters_sha256=digest(a.previous),
             official_actuator_sha256=actuator_hash,encoder_zero_bias=False,hardware_or_training_modified=False))
        if a.self_check:
            c=initial.clone();c[:,1,:]=torch.tensor([.01,.7,.2,3.],device=dev)
            score1,per1,h1=replay(c,records,pack,'self_check_first',capture=True)
            score2,per2,h2=replay(c,records,pack,'self_check_repeat',capture=True)
            torch.testing.assert_close(h1,h2,rtol=0,atol=1e-5);torch.testing.assert_close(per1,per2,rtol=1e-4,atol=1e-8)
            discrimination=(score1[:,0]-score1[:,1]).abs();assert bool((discrimination>1e-8).all())
            save('completed.json',dict(passed=True,scope='Official actuator repeatability, variable clip layout, parameter sensitivity',
                max_repeat_error_rad=float(abs(h1-h2).max()),score_discrimination=discrimination.cpu().tolist()))
            return
        before,before_clip,_=replay(initial,records,pack,'previous_fit_baseline')
        best=old[selected].clone();best_scores=before[:,0].clone();history=[]
        optimizers=[cmaes.CMA(mean=np.clip(2*(best[j].cpu().numpy()-lower[j])/(upper[j]-lower[j])-1,-.9,.9),
                    sigma=.5,bounds=np.tile([-1.,1.],(4,1)),seed=42+j,population_size=population) for j in range(4)]
        save('baseline.json',dict(joints=JOINTS,rmse_rad=best_scores.sqrt().cpu().tolist(),per_record_mse=before_clip[:,0].cpu().tolist()))
        for iteration in range(a.iterations):
            normalized=np.array([[opt.ask() for _ in range(population)] for opt in optimizers])
            values=(normalized+1)/2*(upper-lower)[:,None,:]+lower[:,None,:]
            candidates=torch.tensor(values,dtype=torch.float32,device=dev)
            scores,per,_=replay(candidates,records,pack,f'fit_{iteration+1}')
            minimum,ix=scores.min(1);improved=minimum<best_scores
            best[improved]=candidates[torch.arange(4,device=dev),ix][improved];best_scores=torch.minimum(best_scores,minimum)
            for j,opt in enumerate(optimizers):opt.tell([(normalized[j,k],float(scores[j,k])) for k in range(population)])
            progress=dict(iteration=iteration+1,iterations=a.iterations,joints=JOINTS,best_rmse_rad=best_scores.sqrt().cpu().tolist(),elapsed_s=time.time()-started)
            history.append(progress);save('progress.json',progress);save('history.json',history)
            save('best_fit_only.json',dict(joints=JOINTS,parameters=best.cpu().tolist(),mse=best_scores.cpu().tolist()))
            print('[official PACE retest]',json.dumps(progress),flush=True)
        params=copy.deepcopy(previous)
        for j,name in enumerate(JOINTS):
            v=best[j].cpu().tolist();delay=int(round(v[3]))
            params['joints'][name]=dict(armature=v[0],viscous_friction=v[1],static_dynamic_friction=v[2],
                command_delay_steps=delay,command_delay_seconds=delay*.005,encoder_bias=0.)
        for n in set(NAMES)-set(JOINTS):assert params['joints'][n]==previous['joints'][n]
        params.update(official_actuator_sha256=actuator_hash,manifest_sha256=digest(a.manifest),
            previous_parameters_sha256=digest(a.previous),refitted_joints=JOINTS,holdout_used_for_parameter_selection=False)
        save('pace_parameters.json',params);frozen=digest(a.output/'pace_parameters.json')
        chosen=best[:,None,:].repeat(1,population,1)
        fit_combined,fit_clip,_=replay(chosen,records,pack,'fit_combined_diagnostic',combined=True)
        save('fit_summary.json',dict(joints=JOINTS,previous_rmse_rad=before[:,0].sqrt().cpu().tolist(),
            combined_rmse_rad=fit_combined[:,0].sqrt().cpu().tolist(),records=[dict(entry=e,previous_rmse_rad=float(before_clip[i,0].sqrt()),
            combined_rmse_rad=float(fit_clip[i,0].sqrt())) for i,(e,d) in enumerate(records)]))
        # Open held-out trajectories only after parameter selection is frozen.
        holdout=[item for joint in JOINTS for item in load_records(a.manifest,joint,'validation')]
        hp=pack_recordings(holdout,dev)
        val_before,vb,hb=replay(initial,holdout,hp,'validation_previous',combined=True,capture=True)
        val_after,va,ha=replay(chosen,holdout,hp,'validation_refitted',combined=True,capture=True)
        assert digest(a.output/'pace_parameters.json')==frozen
        validation=dict(joints=JOINTS,previous_rmse_rad=val_before[:,0].sqrt().cpu().tolist(),
            refitted_rmse_rad=val_after[:,0].sqrt().cpu().tolist(),parameters_sha256=frozen,
            holdout_used_for_parameter_selection=False,passed=bool((val_after[:,0]<=val_before[:,0]).all()),
            passed_scope='Independent suspended-robot trajectories; not walking or loaded hardware acceptance',
            records=[dict(entry=e,previous_rmse_rad=float(vb[i,0].sqrt()),refitted_rmse_rad=float(va[i,0].sqrt()),
                     quality=d['quality']) for i,(e,d) in enumerate(holdout)])
        save('validation.json',validation)
        np.savez_compressed(a.output/'validation_trajectories.npz',previous=hb.cpu().numpy(),refitted=ha.cpu().numpy(),
            target=hp['target'].cpu().numpy(),measured=hp['measured'].cpu().numpy(),lengths=hp['lengths'])
        position=(best.cpu().numpy()-lower)/(upper-lower)
        save('bound_diagnostics.json',dict(joints=JOINTS,fields=['armature','viscous_friction','static_dynamic_friction','command_delay_steps'],
             normalized_position=position.tolist(),near_bounds=((position<=.01)|(position>=.99)).tolist()))
        save('completed.json',dict(fit_completed=True,validation_passed=validation['passed'],parameters_sha256=frozen,
             hardware_or_training_modified=False,review_required=True))
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        if a.output.exists():save('failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
