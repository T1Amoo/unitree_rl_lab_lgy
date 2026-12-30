"""Weighted R1 frequency cross-validation with both bounds; final holdouts stay unopened."""
import argparse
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
from coverage_refresh_data import load_records
from fit_batch_data import pack_recordings
from protocol import NAMES
from retest_data import digest,write
from r1_supplement_data import load_records, balanced_scores
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--iterations',type=int,default=60)
p.add_argument('--population',type=int,default=12)
p.add_argument('--self-check',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
assert a.population>=2 and a.iterations>0
if a.output.exists():raise FileExistsError(a.output)
a.output.mkdir(parents=True)
parameter_path=ROOT/'reports/w1196_v8_20261109/all12_refit/pace_parameters.json'
params=json.loads(parameter_path.read_text());parameter_sha=digest(parameter_path)
assert parameter_sha=='d56908090f90bafb7d000066dac96aa3edd772c8bab0d9e52eca92a1b333591a'
manifest_path=a.manifest
manifest=json.loads(manifest_path.read_text());contract=manifest['contract']
records=load_records(manifest_path,'R1','fit')
entries=[e for e,d in records];count=len(records)
import torch as initial_torch
weights=balanced_scores(initial_torch.eye(count),entries,joint_order=['R1'])[0].tolist()
def family(e):
    w=e['wave']
    if w['f0']!=w['f1'] or w['f0']<1:return 'low_frequency'
    if w['f0']==2.:return 'two_hz'
    if w['f0'] in (3.,4.) or len(w.get('harmonics',[1]))>1:return 'high_frequency'
    return 'anchor'
cases=[]
for upper in [3.,6.]:
    for fold in ['all_fit','low_frequency','two_hz','high_frequency']:
        held=[family(e)==fold for e in entries]
        tw=[0. if h else w for w,h in zip(weights,held)];vw=[w if h else 0. for w,h in zip(weights,held)]
        tw=[x/sum(tw) for x in tw];den=sum(vw);vw=[x/den for x in vw] if den else vw
        cases.append(dict(name=f'visc{int(upper)}_{fold}',viscous_upper=upper,fold=fold,
            train_names=[e['name'] for e,h in zip(entries,held) if not h],
            validation_names=[e['name'] for e,h in zip(entries,held) if h],train_weights=tw,
            validation_weights=vw,held_weight_in_full_objective=den))
plan=dict(cases=cases,group7_opened=False,nominal_cv_initial=[.0509,0.,.5,0.],
    weighting=manifest['weighting'],latest_two_2hz_weight_share=.7,low_motion_time_weight=4.,
    cv_initialization='Fixed nominal hardware values; never the R1 full-data fit',
    validation_scope='Held-out frequency families within original fit groups 1-6 plus new fitting records; true 2.3 Hz validation never loaded')
nc=len(cases);envelope=params['torque_speed_envelope']
assert nc==8 and count==22 and all(e['group']!=7 for e in entries)
for relative,expected in contract['hashes'].items():
    if relative.endswith('.usd'):assert digest(ROOT/relative)==expected
write(a.output/'plan.json',{**plan,'entries':entries,'parameters_sha256':parameter_sha,
    'manifest_sha256':digest(manifest_path),'iterations':a.iterations,'population':a.population,
    'fixed_other_eleven_joints':True,'torque_speed_envelope':envelope,'group7_opened':False})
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


def save(name,data):write(a.output/name,data)


def main():
    started=time.time();population=a.population;num_envs=nc*count*population
    robot=W1196_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot';robot.articulation_root_prim_path='/base'
    robot.actuators=official_actuators(params['joints'],max_delay=6)
    for name,act in robot.actuators.items():
        g=envelope['groups']['small' if name.endswith('6') else 'large']
        assert act.effort_limit==g['effort_limit'] and act.velocity_limit==g['velocity_limit']
        act.saturation_effort=g['saturation_effort']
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
    pace=PaceCfg(robot_name='w1196_r1_frequency_cv',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=torch.zeros(49,2))
    cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace);cfg.scene.robot.spawn.articulation_props.fix_root_link=None
    cfg.seed=42;cfg.sim.dt=.005;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=100000
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        art=env.scene['robot'];dev=env.device;r1=NAMES.index('R1')
        assert art.is_fixed_base and all(type(x) is PaceDCMotor and not x.is_implicit_model for x in art.actuators.values())
        assert digest(Path(inspect.getfile(PaceDCMotor)))==params['official_actuator_sha256']
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=dev)
        rows=torch.arange(num_envs,device=dev)
        case_id=torch.arange(nc,device=dev).repeat_interleave(count*population)
        clip_id=torch.arange(count,device=dev).repeat_interleave(population).repeat(nc)
        cand_id=torch.arange(population,device=dev).repeat(nc*count)
        old=torch.tensor([[params['joints'][n][k] for k in ('armature','viscous_friction','static_dynamic_friction','command_delay_steps')] for n in NAMES],device=dev)
        packed=pack_recordings(records,dev,300 if a.self_check else None)
        sample_weights=torch.zeros(count,packed['target'].shape[1],device=dev)
        for i,(_,d) in enumerate(records):
            weight=torch.as_tensor(d.get('fit_sample_weights',torch.ones(len(d['time']))),device=dev)
            start=800 if a.self_check else 0;n=packed['lengths'][i]
            sample_weights[i,:n]=weight[start:start+n]

        tw=torch.tensor([c['train_weights'] for c in cases],device=dev,dtype=torch.float32)
        vw=torch.tensor([c['validation_weights'] for c in cases],device=dev,dtype=torch.float32)
        assert torch.count_nonzero(tw*vw)==0

        @torch.inference_mode()
        def replay(candidates,stage,capture=False):
            assert candidates.shape==(nc,population,4)
            pp=old[None].repeat(num_envs,1,1);pp[:,r1,:]=candidates[case_id,cand_id]
            env.reset()
            pose=torch.cat((env.scene.env_origins+torch.tensor([0.,0.,1.2],device=dev),packed['quaternion'][clip_id]),1)
            art.write_root_pose_to_sim(pose,env_ids=rows)
            art.write_joint_armature_to_sim(pp[:,:,0],joint_ids=ids,env_ids=rows)
            art.write_joint_viscous_friction_coefficient_to_sim(pp[:,:,1],joint_ids=ids,env_ids=rows)
            # Lower the dynamic term before changing static friction, matching the existing fitter.
            art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids,env_ids=rows)
            art.write_joint_friction_coefficient_to_sim(pp[:,:,2],joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(pp[:,:,2],joint_ids=ids,env_ids=rows)
            initial=packed['initial'][clip_id]
            art.write_joint_state_to_sim(initial,packed['velocity'][clip_id],joint_ids=ids,env_ids=rows)
            art.set_joint_position_target(initial,joint_ids=ids)
            art.set_joint_velocity_target(torch.zeros_like(initial),joint_ids=ids)
            art.set_joint_effort_target(torch.zeros_like(initial),joint_ids=ids);env.scene.write_data_to_sim()
            for j,n in enumerate(NAMES):
                motor=art.actuators[n];motor.update_time_lags(pp[:,j,3].round().to(torch.int32));motor.reset(rows)
            torch.testing.assert_close(art.root_physx_view.get_dof_armatures().to(dev)[:,ids],pp[:,:,0])
            lengths=torch.tensor(packed['lengths'],device=dev)[clip_id];steps=packed['target'].shape[1]
            loss=torch.zeros(num_envs,device=dev);actions=torch.zeros(num_envs,12,device=dev)
            history=torch.empty(nc,count,steps,device=dev) if capture else None
            for k in range(steps):
                q=art.data.joint_pos[:,ids[r1]]
                loss+=(q-packed['measured'][clip_id,k,r1]).square()*sample_weights[clip_id,k]
                if capture:history[:,:,k]=q.reshape(nc,count,population)[:,:,0]
                actions[:,ids]=packed['target'][clip_id,torch.minimum(torch.full_like(lengths,k),lengths-1)]
                _,_,terminated,truncated,_=env.step(actions)
                if k%1000==0:
                    assert not terminated.any() and not truncated.any()
                    save('replay_state.json',dict(stage=stage,step=k,steps=steps,elapsed_s=time.time()-started))
            torch.testing.assert_close(art.root_physx_view.get_root_transforms()[:,:3],pose[:,:3],atol=2e-4,rtol=0)
            per=(loss/sample_weights.sum(1)[clip_id]).reshape(nc,count,population)
            assert torch.isfinite(per).all()
            return torch.einsum('kc,kcp->kp',tw,per),per,history

        lower=np.tile([1e-5,0.,0.,0.],(nc,1));upper=np.array([[.2,c['viscous_upper'],2.,6.] for c in cases])
        initial=torch.tensor([old[r1].cpu().tolist() if c['fold']=='all_fit' else plan['nominal_cv_initial'] for c in cases],device=dev)
        if a.self_check:
            test=initial[:,None,:].repeat(1,population,1);test[:,1,:]=torch.tensor([.01,.7,.2,3.],device=dev)
            s1,p1,h1=replay(test,'repeatability_1',capture=True);s2,p2,h2=replay(test,'repeatability_2',capture=True)
            torch.testing.assert_close(h1,h2,atol=1e-5,rtol=0);torch.testing.assert_close(p1,p2,atol=1e-8,rtol=1e-4)
            assert torch.all((s1[:,0]-s1[:,1]).abs()>1e-8)
            perturbed=p1.clone();perturbed[:, :, 0]+=vw*1e6
            torch.testing.assert_close(torch.einsum('kc,kcp->kp',tw,perturbed),s1)
            save('completed.json',dict(passed=True,repeatability_max_rad=float((h1-h2).abs().max()),
                fold_loss_ignores_withheld_values=True,group7_opened=False,all_eight_cases_sensitive=True));return
        before,baseline_per,_=replay(initial[:,None,:].repeat(1,population,1),'nominal_training_baselines')
        best=initial.clone();best_scores=before[:,0].clone();history=[]
        optimizers=[cmaes.CMA(mean=np.clip(2*(initial[i].cpu().numpy()-lower[i])/(upper[i]-lower[i])-1,-.9,.9),
                    sigma=.5,bounds=np.tile([-1.,1.],(4,1)),seed=42,population_size=population) for i in range(nc)]
        save('contract.json',dict(lower=lower.tolist(),upper=upper.tolist(),initial=initial.cpu().tolist(),
            initialization_full_fit_from_all12_but_cv_from_nominal=True,other_joints_parameters_sha256=parameter_sha,
            envelope=envelope,group7_opened=False,num_envs=num_envs,iterations=a.iterations,population=population))
        for iteration in range(a.iterations):
            normalized=np.array([[opt.ask() for _ in range(population)] for opt in optimizers])
            values=(normalized+1)/2*(upper-lower)[:,None,:]+lower[:,None,:]
            cand=torch.tensor(values,dtype=torch.float32,device=dev)
            scores,_,_=replay(cand,f'fit_{iteration+1}')
            minima,ix=scores.min(1);improved=minima<best_scores
            best[improved]=cand[torch.arange(nc,device=dev),ix][improved];best_scores=torch.minimum(best_scores,minima)
            for i,opt in enumerate(optimizers):opt.tell([(normalized[i,k],float(scores[i,k])) for k in range(population)])
            progress=dict(iteration=iteration+1,iterations=a.iterations,cases=[c['name'] for c in cases],
                best_training_rmse_deg=torch.rad2deg(best_scores.sqrt()).cpu().tolist(),elapsed_s=time.time()-started,
                cv_validation_not_used_for_parameter_selection=True,group7_opened=False)
            history.append(progress);save('history.json',history);save('progress.json',progress)
            save('best_training_only.json',dict(cases=[c['name'] for c in cases],values=best.cpu().tolist()))
            print(json.dumps(progress),flush=True)
        # Both candidates are frozen using only fitting data. No holdout replay occurs here.
        import copy
        variants={};cv_models=[]
        for i,c in enumerate(cases):
            v=best[i].cpu().tolist();delay=int(round(v[3]))
            fitted=dict(armature=v[0],viscous_friction=v[1],static_dynamic_friction=v[2],
                command_delay_steps=delay,command_delay_seconds=delay*.005,encoder_bias=0.)
            cv_models.append(dict(case=c,parameters=fitted,best_training_rmse_deg=float(torch.rad2deg(best_scores[i].sqrt()))))
            if c['fold']!='all_fit':continue
            chosen=copy.deepcopy(params);chosen['joints']['R1']=fitted
            chosen.update(previous_parameters_sha256=parameter_sha,manifest_sha256=digest(manifest_path),
                latest_refitted_joints=['R1'],refitted_joints=NAMES,holdout_used_for_parameter_selection=False,
                r1_weighting=manifest['weighting'],r1_viscous_upper=c['viscous_upper'],
                all12_refit_parent_sha256=parameter_sha)
            name=f"visc{int(c['viscous_upper'])}"
            path=a.output/('pace_parameters_'+name+'.json');save(path.name,chosen)
            variants[name]=dict(path=str(path),sha256=digest(path),parameters=fitted,
                best_training_rmse_deg=float(torch.rad2deg(best_scores[i].sqrt())))
        save('cv_frozen_models.json',cv_models)
        frozen_sha=digest(a.output/'cv_frozen_models.json')
        save('frozen_candidates.json',dict(variants=variants,holdout_trajectories_opened=False,
            dataset_sha256=digest(manifest_path),original_parameters_sha256=parameter_sha))
        train_score,per,predicted=replay(best[:,None,:].repeat(1,population,1),'frozen_fit_cv_diagnostic',capture=True)
        cv=torch.einsum('kc,kcp->kp',vw,per)[:,0]
        cv_summary={}
        for bound in [3.,6.]:
            indices=[i for i,c in enumerate(cases) if c['viscous_upper']==bound and c['fold']!='all_fit']
            masses=[cases[i]['held_weight_in_full_objective'] for i in indices]
            value=sum(float(cv[i])*mass for i,mass in zip(indices,masses))/sum(masses)
            cv_summary[str(int(bound))]=dict(weighted_cv_rmse_deg=float(np.rad2deg(np.sqrt(value))),
                per_fold_deg={cases[i]['fold']:float(torch.rad2deg(cv[i].sqrt())) for i in indices},
                fold_weight_in_full_objective={cases[i]['fold']:mass for i,mass in zip(indices,masses)})
        assert digest(a.output/'cv_frozen_models.json')==frozen_sha
        save('weighted_cv.json',dict(bounds=cv_summary,models_frozen_sha256=frozen_sha,
            final_holdouts_opened=False,parameter_search_used_only_each_folds_training_subset=True,
            latest_two_2hz_weight_share=.7,low_motion_time_weight=4.))
        save('fit_summary.json',dict(variants=variants,entries=entries,cases=cases,
            per_record_weighted_rmse_deg=torch.rad2deg(per[:,:,0].sqrt()).cpu().tolist(),
            score_weighting=manifest['weighting'],holdout_trajectories_opened=False))
        np.savez_compressed(a.output/'fit_trajectories.npz',predicted=predicted.cpu().numpy(),
            target=packed['target'].cpu().numpy(),measured=packed['measured'].cpu().numpy(),lengths=packed['lengths'])
        assert digest(parameter_path)==parameter_sha
        save('completed.json',dict(completed=True,variants=variants,holdout_trajectories_opened=False,
            original_parameters_unchanged=True,elapsed_s=time.time()-started))
        print(json.dumps(variants),flush=True)
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        save('failure.json',dict(error=traceback.format_exc()));traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
