"""Check V4 actuator against the fitter and replay all twelve frozen holdouts.

Three replicas per recording: original, independently fitted active joint, and
all fitted joints combined. No parameter is selected or adjusted using holdouts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196_pace'))
from protocol import contract,NAMES,DT
from fit_batch_data import load_recordings,pack_recordings
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parameters',type=Path,required=True)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--fit-dir',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--diagnostic',action='store_true')
p.add_argument('--joints',nargs='+',choices=NAMES,default=NAMES)
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
if not a.diagnostic and a.joints!=NAMES:raise ValueError('Formal replay requires all twelve joints')
c=contract();records=[load_recordings(a.manifest,j,'validation',c)[0] for j in a.joints]
num_envs=len(records)*3
app=AppLauncher(a).app
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils
from pxr import Usd,UsdPhysics
from pace_sim2real import PaceCfg,PaceSim2realEnvCfg,PaceSim2realSceneCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v4.body_env_cfg import W1196V4EnvCfg,apply_pace,verify_v2_equivalence
from plot import plot_comparison
torch.set_num_threads(1)


def main():
    a.output.mkdir(parents=True,exist_ok=False)
    v4=W1196V4EnvCfg();parameters=apply_pace(v4,a.parameters,diagnostic=a.diagnostic);assert verify_v2_equivalence(v4)
    baseline=torch.tensor([*c['armature'],*c['viscous_friction'],*c['friction'],*[0.]*12,0.])
    combined=baseline.clone()
    for j,n in enumerate(NAMES):
        x=parameters['joints'][n];combined[j]=x['armature'];combined[12+j]=x['viscous_friction'];combined[24+j]=x['static_dynamic_friction']
    robot=v4.scene.robot.copy();robot.prim_path='{ENV_REGEX_NS}/Robot';robot.articulation_root_prim_path='/base'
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
    robot.init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,1.2),joint_pos={'joint_'+n:float(x) for n,x in zip(NAMES,c['default_joint_pos'])},joint_vel={'.*':0.})
    scene=PaceSim2realSceneCfg(robot=robot,num_envs=num_envs,env_spacing=2.5)
    scene.sky_light.spawn=sim_utils.DomeLightCfg(intensity=500.)
    pace=PaceCfg(robot_name='w1196',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=torch.stack((baseline,baseline),1))
    cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace)
    cfg.scene.robot.spawn.articulation_props.fix_root_link=None
    cfg.seed=0;cfg.sim.dt=DT;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=100000
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        art=env.scene['robot'];device=env.device
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=device)
        clip=torch.arange(len(records),device=device).repeat_interleave(3);rows=torch.arange(num_envs,device=device)
        data=pack_recordings(records,device)
        params=baseline.repeat(num_envs,1).to(device);delays=torch.zeros(num_envs,12,dtype=torch.long,device=device)
        for i,n in enumerate(a.joints):
            j=NAMES.index(n)
            chosen=json.loads((a.fit_dir/n/'selected_parameters.json').read_text())
            params[i*3+1]=torch.tensor(chosen['parameters'],device=device)
            params[i*3+2]=combined.to(device)
            delays[i*3+1,j]=chosen['delay_steps']
            delays[i*3+2]=torch.tensor([parameters['joints'][key]['command_delay_steps'] for key in NAMES],device=device)
        env.reset()
        pose=torch.cat((env.scene.env_origins+torch.tensor([0.,0.,1.2],device=device),data['quaternion'][clip]),1)
        art.write_root_pose_to_sim(pose,env_ids=rows)
        art.write_joint_armature_to_sim(params[:,:12],joint_ids=ids,env_ids=rows)
        art.write_joint_viscous_friction_coefficient_to_sim(params[:,12:24],joint_ids=ids,env_ids=rows)
        art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids,env_ids=rows)
        art.write_joint_friction_coefficient_to_sim(params[:,24:36],joint_ids=ids,env_ids=rows)
        art.write_joint_dynamic_friction_coefficient_to_sim(params[:,24:36],joint_ids=ids,env_ids=rows)
        art.write_joint_state_to_sim(data['initial'][clip],data['velocity'][clip],joint_ids=ids,env_ids=rows)
        art.set_joint_position_target(data['initial'][clip],joint_ids=ids)
        art.set_joint_velocity_target(torch.zeros(num_envs,12,device=device));art.set_joint_effort_target(torch.zeros(num_envs,12,device=device))
        env.scene.write_data_to_sim()
        for actuator in art.actuators.values():
            local=[NAMES.index(n.removeprefix('joint_')) for n in actuator.joint_names]
            actuator.command_delay.delays.copy_(delays[:,local])
            actuator.command_delay.reset()  # Start known waveform with first-target prehistory.
        steps=data['target'].shape[1];lengths=torch.tensor(data['lengths'],device=device)[clip]
        trajectory=torch.empty(num_envs,steps,12,device=device);actions=torch.zeros(num_envs,12,device=device)
        with torch.inference_mode():
            for k in range(steps):
                trajectory[:,k]=art.data.joint_pos[:,ids]
                actions[:,ids]=data['target'][clip,torch.minimum(torch.full_like(lengths,k),lengths-1)]
                env.step(actions)
        assert torch.isfinite(trajectory).all()
        actual=art.root_physx_view.get_root_transforms()
        torch.testing.assert_close(actual[:,:3],pose[:,:3],atol=2e-4,rtol=0)
        orientation=actual[:,[6,3,4,5]]
        assert float(torch.minimum((orientation-pose[:,3:]).norm(dim=1),(orientation+pose[:,3:]).norm(dim=1)).max())<2e-4
        reports=[]
        for i,n in enumerate(a.joints):
            j=NAMES.index(n)
            entry,record=records[i];count=len(record['time'])
            q=trajectory[i*3:i*3+3,:count].cpu().numpy();real=record['dof_pos'].numpy()
            old=np.load(a.fit_dir/n/'validation_07.npz')
            reference_error=float(np.sqrt(np.mean((q[1,:,j]-old['fitted'][:,j])**2)))
            baseline_error=float(np.sqrt(np.mean((q[0,:,j]-old['baseline'][:,j])**2)))
            if max(reference_error,baseline_error)>1e-4:
                raise ValueError(f'{n} actuator/fitter replay mismatch: {reference_error}, {baseline_error}')
            rmse=np.sqrt(np.mean((q[:,:,j]-real[:,j])**2,axis=1)).tolist()
            reports.append(dict(joint=n,baseline_rmse_rad=rmse[0],single_joint_fit_rmse_rad=rmse[1],
                combined_fit_rmse_rad=rmse[2],new_actuator_vs_fitter_rmse_rad=reference_error,
                original_replay_vs_fitter_rmse_rad=baseline_error,quality=record['quality']))
            np.savez_compressed(a.output/(n+'.npz'),time=record['time'].numpy(),real=real,
                target=data['target'][i,:count].cpu().numpy(),baseline=q[0],single=q[1],fitted=q[2])
            plot_comparison(a.output/(n+'.npz'),a.output/(n+'.png'),n)
        report=dict(passed=True,passed_scope='physical replay equivalence, finite combined model, verified fixed base and original V2 task',
            diagnostic_only=a.diagnostic,joints=a.joints,
            parameters_sha256=hashlib.sha256(a.parameters.read_bytes()).hexdigest(),records=reports,
            all_joints_improved=all(r['combined_fit_rmse_rad']<r['baseline_rmse_rad'] for r in reports),
            worse_than_baseline=[r['joint'] for r in reports if r['combined_fit_rmse_rad']>=r['baseline_rmse_rad']],
            holdout_used_for_parameter_selection=False,encoder_zero_bias=False,training_or_hardware_modified=False)
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print('[V4 REPLAY VALIDATED] '+json.dumps(report),flush=True)
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        a.output.mkdir(parents=True,exist_ok=True)
        (a.output/'failure.json').write_text(json.dumps({'error':traceback.format_exc()},indent=2)+'\n')
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush()
        import os
        os._exit(1)
    else:sys.stdout.flush();app.close()
