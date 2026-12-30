"""Final all-12 holdout replay, same dyno curve, including the new untouched 2.3 Hz clips."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/w1196_pace'))
from curve_spec import candidate
from subset_fit_data import load_records as subset_records, balanced_scores
from coverage_refresh_data import load_records as refresh_records
from fit_batch_data import pack_recordings
from retest_data import digest, write
from protocol import NAMES
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--parameters',type=Path,required=True)
p.add_argument('--supplement-manifest',type=Path,required=True)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
if a.output.exists(): raise FileExistsError(a.output)
a.output.mkdir(parents=True)
parameters_path = a.parameters
parameters = json.loads(parameters_path.read_text());parameter_sha=digest(parameters_path)
baseline_path=ROOT/'reports/w1196_pace_full_20261109/official_fit/pace_parameters.json'
baseline=json.loads(baseline_path.read_text())
assert digest(baseline_path)=='dd5d55e2f6906a0a642b230275690d0f6620a9220d62b8c5ef2659779dac2568'
curve=parameters['torque_speed_envelope'];assert curve==candidate()
write(a.output/'candidate_envelope.json',curve)
from composed_fit_data import load_records as composed_records
from r1_supplement_data import load_records as supplement_records
sources=[ROOT/'reports/w1196_v8_20261109/all12_dataset/manifest.json',a.supplement_manifest]
contract=json.loads(sources[0].read_text())['contract']
records=[]
for joint in NAMES:
    for e,d in composed_records(sources[0],joint,'validation'):
        records.append(({**e,'dataset_role':'validation'},d))
for e,d in supplement_records(sources[1],'R1','validation'):
    if e['origin']=='supplement':records.append(({**e,'dataset_role':'validation'},d))
assert len(records)==48
assert len({e['raw_sha256'] for e,d in records})==len(records)
for relative, expected in contract['hashes'].items():
    if relative.endswith('.usd'): assert digest(ROOT/relative)==expected
app=AppLauncher(a).app
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import ArticulationCfg
from pxr import Usd, UsdPhysics
from pace_sim2real import PaceCfg, PaceSim2realEnvCfg, PaceSim2realSceneCfg
from pace_sim2real.utils import PaceDCMotor
from unitree_rl_lab.tasks.locomotion.robots.w1196_v5.body_env_cfg import official_actuators
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_CFG
torch.set_num_threads(1)


def main():
    started=time.time()
    count=len(records)
    # Adjacent twins share recorded initial states, PD, curve and commands; dynamic fits differ.
    num_envs=count*2
    robot=W1196_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot';robot.articulation_root_prim_path='/base'
    robot.actuators=official_actuators(parameters['joints'],max_delay=6)
    for name,motor in robot.actuators.items():
        motor.saturation_effort=curve['groups']['small' if name.endswith('6') else 'large']['saturation_effort']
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
    pace=PaceCfg(robot_name='w1196_v8_curve_only_replay',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=torch.zeros(49,2))
    cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace);cfg.scene.robot.spawn.articulation_props.fix_root_link=None
    cfg.seed=42;cfg.sim.dt=.005;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=100000
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        art=env.scene['robot'];dev=env.device
        assert art.is_fixed_base and all(type(x) is PaceDCMotor and not x.is_implicit_model for x in art.actuators.values())
        assert digest(Path(inspect.getfile(PaceDCMotor)))==parameters['official_actuator_sha256']
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=dev)
        rows=torch.arange(num_envs,device=dev)
        clip=torch.arange(count,device=dev).repeat_interleave(2)
        active=torch.tensor([NAMES.index(e['joint']) for e,d in records],device=dev)[clip]
        variant=rows%2
        pack=pack_recordings(records,dev)
        env.reset()
        pose=torch.cat((env.scene.env_origins+torch.tensor([0.,0.,1.2],device=dev),pack['quaternion'][clip]),1)
        art.write_root_pose_to_sim(pose,env_ids=rows)
        values=torch.tensor([[[p['joints'][n][k] for k in ('armature','viscous_friction','static_dynamic_friction')] for n in NAMES] for p in (baseline,parameters)],device=dev)[variant]
        art.write_joint_armature_to_sim(values[:,:,0],joint_ids=ids,env_ids=rows)
        art.write_joint_viscous_friction_coefficient_to_sim(values[:,:,1],joint_ids=ids,env_ids=rows)
        art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids,env_ids=rows)
        art.write_joint_friction_coefficient_to_sim(values[:,:,2],joint_ids=ids,env_ids=rows)
        art.write_joint_dynamic_friction_coefficient_to_sim(values[:,:,2],joint_ids=ids,env_ids=rows)
        initial=pack['initial'][clip]
        art.write_joint_state_to_sim(initial,pack['velocity'][clip],joint_ids=ids,env_ids=rows)
        art.set_joint_position_target(initial,joint_ids=ids)
        art.set_joint_velocity_target(torch.zeros_like(initial),joint_ids=ids)
        art.set_joint_effort_target(torch.zeros_like(initial),joint_ids=ids)
        env.scene.write_data_to_sim()
        runtime={}
        for n,motor in art.actuators.items():
            g=curve['groups']['small' if n.endswith('6') else 'large']
            assert motor._saturation_effort==g['saturation_effort']
            delay=torch.where(variant==0,baseline['joints'][n]['command_delay_steps'],parameters['joints'][n]['command_delay_steps']).to(torch.int32)
            motor.update_time_lags(delay);motor.reset(rows)
            assert torch.allclose(motor.effort_limit,torch.full_like(motor.effort_limit,g['effort_limit']))
            runtime[n]=dict(saturation_effort=g['saturation_effort'],old=baseline['joints'][n],new=parameters['joints'][n])
        torch.testing.assert_close(art.root_physx_view.get_dof_armatures().to(dev)[:,ids],values[:,:,0])
        lengths=torch.tensor(pack['lengths'],device=dev)[clip];steps=pack['target'].shape[1]
        predicted=torch.empty(count,2,steps,device=dev)
        saturated=torch.empty_like(predicted,dtype=torch.bool)
        applied=torch.empty_like(predicted)
        loss=torch.zeros(num_envs,device=dev)
        actions=torch.zeros(num_envs,12,device=dev)
        for k in range(steps):
            q=art.data.joint_pos[rows,ids[active]]
            loss+=(q-pack['measured'][clip,k,active]).square()*(k<lengths)
            predicted[:,:,k]=q.reshape(count,2)
            actions[:,ids]=pack['target'][clip,torch.minimum(torch.full_like(lengths,k),lengths-1)]
            _,_,terminated,truncated,_=env.step(actions)
            computed=torch.cat([art.actuators[n].computed_effort for n in NAMES],dim=1)
            effort=torch.cat([art.actuators[n].applied_effort for n in NAMES],dim=1)
            saturated[:,:,k]=((computed[rows,active]-effort[rows,active]).abs()>1e-5).reshape(count,2)
            applied[:,:,k]=effort[rows,active].reshape(count,2)
            if k%1000==0:
                assert not terminated.any() and not truncated.any()
                # Assert both twins really execute the official four-quadrant
                # curve, including nonzero speeds and braking directions.
                for motor in art.actuators.values():
                    v=motor._joint_vel
                    hi=torch.minimum(motor.effort_limit,motor._saturation_effort*(1-v/motor.velocity_limit))
                    lo=torch.maximum(-motor.effort_limit,motor._saturation_effort*(-1-v/motor.velocity_limit))
                    torch.testing.assert_close(motor.applied_effort,torch.clamp(motor.computed_effort,lo,hi))
                state=dict(stage='final_all12_validation',step=k,steps=steps,elapsed_s=time.time()-started)
                write(a.output/'progress.json',state);print(json.dumps(state),flush=True)
        assert torch.isfinite(loss).all()
        torch.testing.assert_close(art.root_physx_view.get_root_transforms()[:,:3],pose[:,:3],atol=2e-4,rtol=0)
        per=(loss/lengths).reshape(count,2)
        pred=predicted.cpu().numpy();sat=saturated.cpu().numpy();tau=applied.cpu().numpy()
        per_clips=[]
        for i,(e,d) in enumerate(records):
            n=pack['lengths'][i]
            per_clips.append(dict(entry=e,old_rmse_rad=float(per[i,0].sqrt()),new_rmse_rad=float(per[i,1].sqrt()),
                curve_prediction_difference_rmse_rad=float(np.sqrt(np.mean((pred[i,1,:n]-pred[i,0,:n])**2))),
                old_saturation_fraction=float(sat[i,0,:n].mean()),new_saturation_fraction=float(sat[i,1,:n].mean()),
                fixed_base_accepted=d['quality']['fixed_base_accepted'],
                max_base_rotation_rad=d['quality']['max_base_rotation_rad'],max_base_gyro_rad_s=d['quality']['max_base_gyro_rad_s']))
        score=balanced_scores(per,[e for e,d in records],joint_order=NAMES).sqrt()
        result=dict(parameters_sha256=parameter_sha,baseline_parameters_sha256=digest(baseline_path),
            replay_complete=True,joint_order=NAMES,holdout_used_for_parameter_selection=False,
            source_manifests={str(x.relative_to(ROOT)):digest(x) for x in sources},
            candidate_envelope=curve,runtime_envelopes=runtime,records=per_clips,
            previous_rmse_deg=torch.rad2deg(score[:,0]).cpu().tolist(),
            final_rmse_deg=torch.rad2deg(score[:,1]).cpu().tolist(),
            strict_no_regression=bool((score[:,1]<=score[:,0]).all()),
            fixed_base=True,recorded_initial_orientation=True,
            simulation_dt=.005,hardware_or_training_modified=False,
            scope='Recorded joint-identification holdouts; not walking/contact acceptance')
        result['supplement_2p3_hz']=[r for r in per_clips if r['entry']['origin']=='supplement']
        assert digest(parameters_path)==parameter_sha
        np.savez_compressed(a.output/'trajectories.npz',predicted=pred,saturated=sat,applied_effort=tau,
            target=pack['target'].cpu().numpy(),measured=pack['measured'].cpu().numpy(),lengths=pack['lengths'])
        write(a.output/'validation.json',result)
        write(a.output/'completed.json',dict(completed=True,parameters_refitted=True,parameters_sha256=parameter_sha,
            records=count,fit_records=0,validation_records=48,elapsed_s=time.time()-started))
        print(json.dumps({k:result[k] for k in ['previous_rmse_deg','final_rmse_deg','strict_no_regression']}),flush=True)
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        write(a.output/'failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
