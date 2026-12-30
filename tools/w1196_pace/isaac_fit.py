"""W1196 PACE generate/fit/validate using original implicit PD and a command delay queue.

All optimization is offline. There is no ROS import, motor connection or training-config writer.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
from protocol import ROOT,NAMES,DT,Chirp,add_chirp_args,chirp_from_args,contract,write_json
from replay_support import replay_inputs
from dataset import check_dataset_use


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['generate','fit','validate'])
    add_chirp_args(p)
    p.add_argument('--data',type=Path);p.add_argument('--params',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=32)
    p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--truth-armature',type=float,default=.08)
    p.add_argument('--truth-viscous',type=float,default=.25)
    p.add_argument('--truth-friction',type=float,default=.15)
    p.add_argument('--truth-delay',type=int,default=2)
    p.add_argument('--allow-training-replay',action='store_true')
    AppLauncher.add_app_launcher_args(p)
    a=p.parse_args()
    if a.num_envs<4 or a.iterations<1:p.error('Use >=4 environments and >=1 iteration')
    if a.output.exists():raise FileExistsError(a.output)
    import torch
    torch.set_num_threads(1)
    c=contract();data_hash=None
    if a.mode=='generate':
        spec=chirp_from_args(a);j=NAMES.index(spec.joint)
        time=np.arange(int(round(spec.total/DT)))*DT
        targets=np.stack([spec.target(c['default_joint_pos'],t) for t in time])
        data={'time':torch.tensor(time),'des_dof_pos':torch.tensor(targets,dtype=torch.float32),
              'dof_pos':torch.tensor(targets,dtype=torch.float32),'dof_vel':torch.zeros(len(time),12),
              'joint_names':NAMES,'active_joint':spec.joint,'base_quaternion':[1.,0.,0.,0.],
              'contract':c,'source':'synthetic_isaac','chirp':asdict(spec)}
    else:
        if a.data is None:p.error('--data required')
        data=torch.load(a.data,map_location='cpu',weights_only=True)
        data_hash=hashlib.sha256(a.data.read_bytes()).hexdigest()
        if data['joint_names']!=NAMES or data['contract']['hashes']!=c['hashes']:
            raise ValueError('Dataset joint order/model/actuator provenance differs from current contract')
        j=NAMES.index(data['active_joint'])
        for key in ('dof_pos','dof_vel','des_dof_pos'):
            if data[key].shape!=(len(data['time']),12) or not torch.isfinite(data[key]).all():
                raise ValueError('Invalid dataset '+key)
        if not torch.allclose(torch.diff(data['time']).double(),torch.full((len(data['time'])-1,),DT,dtype=torch.float64),atol=1e-7,rtol=0):
            raise ValueError('Dataset must be uniformly sampled at 200 Hz; use dataset.py')
        check_dataset_use(data,a.mode,allow_training_replay=a.allow_training_replay)
    provenance={'dataset_use':data.get('dataset_use'),'sequence':data.get('sequence'),
                'quality':data.get('quality'),
                'input_raw_sha256':data.get('quality',{}).get('raw_sha256')}
    for warning in data.get('quality',{}).get('warnings',[]):
        print('[exploratory data] '+warning,flush=True)
    replay_target,replay_initial,replay_velocity=replay_inputs(data)
    baseline=torch.tensor([*c['armature'],*c['viscous_friction'],*c['friction'],*[0.]*12,0.],dtype=torch.float32)
    bounds=torch.stack([baseline,baseline],dim=1)
    bounds[j]=torch.tensor([1e-5,.02 if NAMES[j].endswith('6') else .2])
    bounds[12+j]=torch.tensor([0.,1.5]);bounds[24+j]=torch.tensor([0.,1.])
    bounds[48]=torch.tensor([0.,6.])  # 0..30ms input transport delay, not feedback/torque delay.
    a.output.mkdir(parents=True)
    write_json(a.output/'contract.json',{'contract':c,'bounds':bounds.tolist(),'active_joint':NAMES[j],
        'encoder_bias_fixed_zero':True,'actuator':'original ImplicitActuator; delay on commands before simulation',
        'base_model':'fixed base at recorded IMU orientation; flagged moving-base inputs are exploratory only',
        'input_sha256':data_hash,'support_pose_override':data.get('support_pose_override'),
        'dataset_provenance':provenance})
    app=AppLauncher(a).app
    env=None
    try:
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.assets import ArticulationCfg
        import isaaclab.sim as sim_utils
        from pxr import Usd,UsdPhysics
        from pace_sim2real import PaceCfg,PaceSim2realEnvCfg,PaceSim2realSceneCfg,CMAESOptimizer
        import cmaes
        cfg_path=ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196_cfg.py'
        module_spec=importlib.util.spec_from_file_location('w1196_identification_asset',cfg_path)
        module=importlib.util.module_from_spec(module_spec);sys.modules[module_spec.name]=module;module_spec.loader.exec_module(module)
        robot=module.W1196_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot'
        robot.articulation_root_prim_path='/base'
        @sim_utils.clone
        def spawn_fixed_robot(prim_path,spawn_cfg,translation=None,orientation=None):
            # W1196 also has a legacy non-rigid worldBody articulation marker.
            # Anchor the actual base/base rigid body in the spawned stage only.
            prim=sim_utils.spawn_from_usd(prim_path,spawn_cfg,translation=translation,orientation=orientation)
            stage=prim.GetStage();base_path=prim.GetPath().AppendPath('base/base')
            base=stage.GetPrimAtPath(base_path)
            if not base.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('W1196 rigid base path changed')
            for item in Usd.PrimRange(prim):
                if item!=base and item.HasAPI(UsdPhysics.ArticulationRootAPI):item.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            UsdPhysics.ArticulationRootAPI.Apply(base)
            # IsaacLab moves the root API to /base when making the fixed joint;
            # this is needed for PhysX to recognize a reduced-coordinate fixed base.
            sim_utils.modify_articulation_root_properties(str(base_path),
                spawn_cfg.articulation_props.replace(fix_root_link=True),stage)
            return prim
        robot.spawn.func=spawn_fixed_robot
        robot.init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,1.2),rot=tuple(data['base_quaternion']),
            joint_pos={'joint_'+n:float(v) for n,v in zip(NAMES,replay_initial)},joint_vel={'.*':0.})
        scene=PaceSim2realSceneCfg(robot=robot,num_envs=a.num_envs,env_spacing=2.5)
        scene.sky_light.spawn=sim_utils.DomeLightCfg(intensity=500.)
        pace=PaceCfg(robot_name='w1196',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=bounds)
        cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace)
        cfg.scene.robot.spawn.articulation_props.fix_root_link=None
        cfg.seed=0
        cfg.sim.dt=DT;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=1000
        env=ManagerBasedRLEnv(cfg=cfg)
        art=env.scene['robot'];device=env.device
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=device)
        if not art.is_fixed_base:raise ValueError('Expected fixed-base identification asset')
        for key,actual in [('stiffness',art.data.default_joint_stiffness),('damping',art.data.default_joint_damping),('armature',art.data.default_joint_armature)]:
            torch.testing.assert_close(actual[0,ids],torch.tensor(c[key],device=device),atol=1e-6,rtol=1e-5)
        if any(type(x).__name__!='ImplicitActuator' for x in art.actuators.values()):
            raise ValueError('Unexpected actuator replacement')
        target=torch.as_tensor(replay_target,device=device);measured=data['dof_pos'].to(device)
        initial=torch.as_tensor(replay_initial,device=device).repeat(a.num_envs,1)
        initial_vel=torch.as_tensor(replay_velocity,device=device).repeat(a.num_envs,1)

        def reset_parameters(params):
            env.reset()
            rows=torch.arange(a.num_envs,device=device)
            art.write_joint_armature_to_sim(params[:,:12],joint_ids=ids,env_ids=rows)
            art.write_joint_viscous_friction_coefficient_to_sim(params[:,12:24],joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids,env_ids=rows)
            art.write_joint_friction_coefficient_to_sim(params[:,24:36],joint_ids=ids,env_ids=rows)
            art.write_joint_dynamic_friction_coefficient_to_sim(params[:,24:36],joint_ids=ids,env_ids=rows)
            art.write_joint_state_to_sim(initial,initial_vel,joint_ids=ids,env_ids=rows)
            art.set_joint_position_target(initial,joint_ids=ids)
            art.set_joint_velocity_target(torch.zeros_like(initial),joint_ids=ids)
            art.set_joint_effort_target(torch.zeros_like(initial),joint_ids=ids)
            env.scene.write_data_to_sim()

        @torch.inference_mode()
        def replay(params):
            reset_parameters(params)
            delay=params[:,48].long()
            if torch.any(delay<0) or torch.any(delay>6) or torch.count_nonzero(params[:,36:48]):
                raise ValueError('Only 0..6 command-delay steps and zero encoder bias supported')
            trajectory=torch.empty((a.num_envs,len(target),12),device=device)
            velocity=torch.empty_like(trajectory)
            actions=torch.zeros((a.num_envs,12),device=device)
            with torch.inference_mode():
                for k in range(len(target)):
                    trajectory[:,k]=art.data.joint_pos[:,ids]
                    velocity[:,k]=art.data.joint_vel[:,ids]
                    actions[:,ids]=target[(k-delay).clamp(min=0)]
                    env.step(actions)
            if not torch.isfinite(trajectory).all():raise ValueError('Nonfinite simulation')
            return trajectory,velocity

        if a.mode=='generate':
            truth=baseline.clone()
            truth[j]=a.truth_armature;truth[12+j]=a.truth_viscous;truth[24+j]=a.truth_friction;truth[48]=a.truth_delay
            if torch.any(truth<bounds[:,0]) or torch.any(truth>bounds[:,1]):raise ValueError('Synthetic truth outside proposed search bounds')
            q,dq=replay(truth.to(device).repeat(a.num_envs,1))
            data['dof_pos']=q[0].cpu();data['dof_vel']=dq[0].cpu();data['synthetic_truth']=truth.tolist()
            torch.save(data,a.output/'dataset.pt')
            write_json(a.output/'result.json',{'synthetic':True,'samples':len(target),'joint':NAMES[j],
                        'actuator_contract_verified':True,'truth':truth.tolist()})
            print('Synthetic W1196 dataset:',a.output/'dataset.pt',flush=True);return

        base_q,_=replay(baseline.to(device).repeat(a.num_envs,1))
        base_score=torch.mean((base_q[:,:,j]-measured[:,j])**2,dim=1)
        best_score=float(base_score[0]);best=baseline.clone();best_q=base_q[0].clone()
        history=[]
        if a.mode=='fit':
            class ReducedPACE(CMAESOptimizer):
                """Reuse PACE CMA-ES evolution/logging with only the four identifiable dimensions."""
                active=None
                def __init__(self):
                    super().__init__(bounds.to(device),a.num_envs,str(a.output/'optimization'),NAMES,
                                     a.iterations,data,device,epsilon=None,save_interval=0)
                    self.active=torch.nonzero(bounds[:,0]!=bounds[:,1]).flatten().to(device)
                    self.optimizer=cmaes.CMA(mean=np.zeros(len(self.active)),sigma=.5,
                        bounds=np.tile([-1.,1.],(len(self.active),1)),seed=0,population_size=a.num_envs)
                    self.params=torch.zeros(a.num_envs,len(self.active),device=device)
                    self._reset_population()

                def _params_to_sim_params(self,params):
                    if self.active is not None:
                        expanded=torch.zeros((*params.shape[:-1],49),device=params.device,dtype=params.dtype)
                        expanded[...,self.active]=params;params=expanded
                    return super()._params_to_sim_params(params)

            opt=ReducedPACE()
            try:
                for iteration in range(a.iterations):
                    trajectories,_=replay(opt.sim_params)
                    scores=torch.mean((trajectories[:,:,j]-measured[:,j])**2,dim=1)
                    k=int(torch.argmin(scores));score=float(scores[k])
                    if score<best_score:
                        best_score=score;best=opt.sim_params[k].detach().cpu().clone();best_q=trajectories[k].clone()
                    history.append({'iteration':iteration,'best_rmse':float(np.sqrt(best_score)),
                                    'population_min_rmse':float(torch.sqrt(scores[k]))})
                    # PACE evolve() averages accumulated SSE over scores_counter.
                    opt.scores=scores*len(target);opt.scores_counter=len(target)
                    opt.sim_dof_pos_buffer=trajectories
                    opt.evolve()
                    write_json(a.output/'progress.json',history)
                    print(f'[W1196 PACE] {iteration+1}/{a.iterations}: best RMSE={np.sqrt(best_score):.7f} rad',flush=True)
            finally:opt.close()
            chosen={'joint_names':NAMES,'active_joint':NAMES[j],'parameters':best.tolist(),
                    'delay_steps':int(best[48]),'delay_seconds':int(best[48])*DT,
                    'dt':DT,'input_sha256':data_hash,'contract_hashes':c['hashes'],
                    'input_raw_sha256':provenance['input_raw_sha256'],'dataset_provenance':provenance,
                    'training_or_hardware_modified':False,'selected_by':'lowest observed tested score, including nominal baseline'}
            write_json(a.output/'selected_parameters.json',chosen)
        else:
            if a.params is None:p.error('--params required for validate')
            chosen=json.loads(a.params.read_text())
            same_recording=(chosen['input_sha256']==data_hash or
                (provenance['input_raw_sha256'] is not None and
                 chosen.get('input_raw_sha256')==provenance['input_raw_sha256']))
            if same_recording and not a.allow_training_replay:
                raise ValueError('Validation requires a distinct held-out recording; use --allow-training-replay only for diagnostics')
            if chosen['contract_hashes']!=c['hashes'] or chosen['active_joint']!=NAMES[j]:raise ValueError('Parameter provenance mismatch')
            best=torch.tensor(chosen['parameters'],dtype=torch.float32)
            fitted,_=replay(best.to(device).repeat(a.num_envs,1));best_q=fitted[0]
            best_score=float(torch.mean((best_q[:,j]-measured[:,j])**2))
        report={'active_joint':NAMES[j],'samples':len(target),'baseline_rmse_rad':float(torch.sqrt(base_score[0])),
                'selected_rmse_rad':float(np.sqrt(best_score)), 'source':data.get('source'),
                'validation_is_held_out':bool(a.mode=='validate' and not same_recording
                    and data.get('dataset_use')!='fit' and data.get('sequence',{}).get('role') not in ('fit','repeatability')),
                'dataset_provenance':provenance,
                'fit_dataset_provenance':chosen.get('dataset_provenance'),
                'all_joint_rmse_rad':torch.sqrt(torch.mean((best_q-measured)**2,dim=0)).cpu().tolist(),
                'physics_dt':DT,'fixed_base':True,'original_implicit_pd':True,'encoder_bias_fixed_zero':True,
                'known_limits':'Host receipt timestamps identify effective command/feedback-chain lag; firmware torque caps unverified. Fixed-base model excludes waist translation.'}
        if 'synthetic_truth' in data:
            truth_q,_=replay(torch.tensor(data['synthetic_truth'],device=device).repeat(a.num_envs,1))
            report['known_truth_replay_rmse_rad']=float(torch.sqrt(torch.mean((truth_q[0,:,j]-measured[:,j])**2)))
        if data.get('support_pose_override'):
            report['support_pose_override']=data['support_pose_override']
            support_joint=data['support_pose_override']['joint']
            report['noncomparable_real_sim_joints']=[support_joint]
            report['all_joint_rmse_rad'][NAMES.index(support_joint)]=None
        write_json(a.output/'result.json',report)
        np.savez_compressed(a.output/'comparison.npz',time=data['time'].numpy(),target=target.cpu().numpy(),
                            real=measured.cpu().numpy(),baseline=base_q[0].cpu().numpy(),fitted=best_q.cpu().numpy())
        from plot import plot_comparison
        plot_comparison(a.output/'comparison.npz',a.output/'comparison.png',NAMES[j])
        print(json.dumps(report,indent=2),flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        write_json(a.output/'failure.json',{'error':traceback.format_exc()})
        raise
    finally:
        if env is not None:env.close()
        app.close()


if __name__=='__main__':main()
