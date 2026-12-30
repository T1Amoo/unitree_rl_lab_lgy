"""Offline native PACE model screening of all high-speed targets and transitions."""
import argparse,json,hashlib,inspect,sys,traceback,os
from pathlib import Path
import numpy as np
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
p.add_argument('--profile',choices=['highspeed_retest','coverage_v8','paired_hips'],default='highspeed_retest')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
app=AppLauncher(a).app
import torch
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv
from pxr import Usd,UsdPhysics
from pace_sim2real import PaceCfg,PaceSim2realEnvCfg,PaceSim2realSceneCfg
from pace_sim2real.utils import PaceDCMotor
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_CFG
from unitree_rl_lab.tasks.locomotion.robots.w1196_v5.body_env_cfg import official_actuators
if a.profile=='paired_hips':
    from paired_hips import load_plan,fingerprint,ACTIVE
    from coverage_campaign import guard_profile
elif a.profile=='coverage_v8':
    from coverage_campaign import load_plan,fingerprint,guard_profile
else:
    from highspeed import load_plan,fingerprint,guard_profile
from protocol import ROOT,NAMES

torch.set_num_threads(1)
def save(name,data):(a.output/name).write_text(json.dumps(data,indent=2)+'\n')
def main():
    a.output.mkdir(parents=True,exist_ok=False)
    parameters_path=ROOT/('reports/w1196_pace_retest_20261106/official_retest_fit/pace_parameters.json' if a.profile in ('coverage_v8','paired_hips') else 'reports/w1196_v5_20261106/official_fit/pace_parameters.json')
    fitted=json.loads(parameters_path.read_text())['joints'];nominal=official_actuators()
    cases=[];targets=[];starts=[];params=[];joint_ids=[]
    default=np.array([-.1,0,0,.2,-.1,0]*2)
    paired=a.profile=='paired_hips'
    for joint in (['L1','R1'] if paired else NAMES if a.profile=='coverage_v8' else ['L4','L6','R4','R6']):
        plan,steps=load_plan('L1R1' if paired else joint);j=NAMES.index(joint)
        for fixture in (['paired_default'] if paired else ['mapped_default','actual_fixture']):
            posture=default.copy()
            if fixture=='actual_fixture':
                degrees=plan['support_degrees']['left_tests' if joint[0]=='L' else 'right_tests'] if a.profile=='coverage_v8' else (-90 if joint[0]=='L' else 90)
                posture[NAMES.index('R2' if joint[0]=='L' else 'L2')]=np.deg2rad(degrees)
            previous=posture.copy()
            for step in steps:
                center=posture.copy();wave=step['wave']
                if paired:center[ACTIVE]=[step['center_rad'],step['right_center_rad']]
                else:center[j]=step['center_rad']
                t=np.arange(0,6+wave.total,.005)
                blend=.5-.5*np.cos(np.pi*np.clip(t/4,0,1))
                target=previous[None,:]+blend[:,None]*(center-previous)[None,:]
                active=t>=6
                if paired:
                    target[active,ACTIVE[0]]=center[ACTIVE[0]]+wave.offset(t[active]-6)
                    target[active,ACTIVE[1]]=center[ACTIVE[1]]-wave.offset(t[active]-6)
                else:target[active,j]=center[j]+wave.offset(t[active]-6)
                for model in ['nominal','fitted']:
                    cases.append(dict(joint=joint,record=step['name'],group=step['group'],model=model,fixture=fixture,length=len(t),start=previous.tolist(),center=center.tolist()))
                    targets.append(target);starts.append(previous.copy());joint_ids.append(j)
                    params.append([[fitted[n]['armature'],fitted[n]['viscous_friction'],fitted[n]['static_dynamic_friction'],fitted[n]['command_delay_steps']] if model=='fitted' else [nominal[n].armature,nominal[n].viscous_friction,nominal[n].friction,0] for n in NAMES])
                previous=center
    count=len(cases);robot=W1196_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot';robot.articulation_root_prim_path='/base';robot.actuators=official_actuators(max_delay=6)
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

    scene=PaceSim2realSceneCfg(robot=robot,num_envs=count,env_spacing=2.5)
    pace=PaceCfg(robot_name='w1196_highspeed_screen',data_dir='',joint_order=['joint_'+n for n in NAMES],bounds_params=torch.zeros(49,2))
    cfg=PaceSim2realEnvCfg(scene=scene,sim2real=pace);cfg.scene.robot.spawn.articulation_props.fix_root_link=None
    cfg.sim.dt=.005;cfg.decimation=1;cfg.sim.device=a.device;cfg.sim.render_interval=100000
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        art=env.scene['robot'];dev=env.device
        assert art.is_fixed_base and all(type(x) is PaceDCMotor and not x.is_implicit_model for x in art.actuators.values())
        ids=torch.tensor([art.joint_names.index('joint_'+n) for n in NAMES],device=dev);rows=torch.arange(count,device=dev)
        j=torch.tensor(joint_ids,device=dev);lengths=torch.tensor([len(x) for x in targets],device=dev);steps=int(lengths.max())
        desired=torch.tensor(np.stack([np.pad(x,((0,steps-len(x)),(0,0)),mode='edge') for x in targets]),device=dev,dtype=torch.float32)
        initial=torch.tensor(np.array(starts),device=dev,dtype=torch.float32);pp=torch.tensor(params,device=dev,dtype=torch.float32)
        env.reset();pose=art.data.default_root_state[:,:7].clone();pose[:,:3]=env.scene.env_origins+torch.tensor([0.,0.,1.2],device=dev)
        art.write_root_pose_to_sim(pose);art.write_joint_state_to_sim(initial,torch.zeros_like(initial),joint_ids=ids)
        art.write_joint_armature_to_sim(pp[:,:,0],joint_ids=ids);art.write_joint_viscous_friction_coefficient_to_sim(pp[:,:,1],joint_ids=ids)
        art.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ids);art.write_joint_friction_coefficient_to_sim(pp[:,:,2],joint_ids=ids);art.write_joint_dynamic_friction_coefficient_to_sim(pp[:,:,2],joint_ids=ids)
        art.set_joint_position_target(initial,joint_ids=ids);art.set_joint_velocity_target(torch.zeros_like(initial),joint_ids=ids);art.set_joint_effort_target(torch.zeros_like(initial),joint_ids=ids);env.scene.write_data_to_sim()
        for k,n in enumerate(NAMES):art.actuators[n].update_time_lags(pp[:,k,3].to(torch.int32));art.actuators[n].reset(rows)
        qlog=torch.zeros(count,steps,device=dev);vlog=torch.zeros_like(qlog);clipped=torch.zeros(count,device=dev)
        max_other_speed=torch.zeros(count,device=dev);max_other_error=torch.zeros_like(max_other_speed);max_effort=torch.zeros_like(pp[:,:,0]);actions=torch.zeros(count,12,device=dev)
        for k in range(steps):
            actions[:,ids]=desired[:,k];_,_,term,trunc,_=env.step(actions)
            if term.any() or trunc.any():raise ValueError('Unexpected reset')
            q=art.data.joint_pos[:,ids];v=art.data.joint_vel[:,ids];valid=k<lengths
            if not torch.isfinite(q).all() or not torch.isfinite(v).all():raise ValueError('Nonfinite dynamics')
            qlog[:,k]=q[rows,j];vlog[:,k]=v[rows,j]
            other_speed=v.abs().clone();other_error=(q-desired[:,k]).abs()
            if paired:other_speed[:,ACTIVE]=0;other_error[:,ACTIVE]=0
            else:other_speed[rows,j]=0;other_error[rows,j]=0
            max_other_speed=torch.maximum(max_other_speed,other_speed.max(1).values*valid)
            max_other_error=torch.maximum(max_other_error,other_error.max(1).values*valid)
            max_effort=torch.maximum(max_effort,art.data.applied_torque[:,ids].abs()*valid[:,None])
            clip=torch.stack([(act.computed_effort-act.applied_effort).abs().squeeze(-1) for act in art.actuators.values()],1)
            clipped+=(clip[rows,j]>1e-4)*valid
            if k%1000==0:print('screen step',k,'/',steps,flush=True)
        q=qlog.cpu().numpy();v=vlog.cpu().numpy();tar=desired[rows,:,j].cpu().numpy()
        for i,c in enumerate(cases):
            n=c['length'];e=abs(q[i,:n]-tar[i,:n]);s=1200
            c.update(peak_measured_speed_rad_s=float(abs(v[i,:n]).max()),peak_tracking_error_rad=float(e.max()),
                active_rmse_rad=float(np.sqrt(np.mean(e[s:]**2))),torque_clip_fraction=float(clipped[i]/n),
                max_other_speed_rad_s=float(max_other_speed[i]),max_other_tracking_error_rad=float(max_other_error[i]),
                max_effort_nm=max_effort[i].cpu().tolist(),actual_q_min_rad=float(q[i,:n].min()),actual_q_max_rad=float(q[i,:n].max()))
        np.savez_compressed(a.output/'trajectories.npz',q=q,dq=v,target=tar)
        save('result.json',dict(passed=True,scope='Native official actuator finite replay with model self-collisions enabled; no real fixture geometry or measured torque guarantee.',plan_sha256=fingerprint(),official_actuator_sha256=hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest(),parameters_sha256=hashlib.sha256(parameters_path.read_bytes()).hexdigest(),cases=cases))
    finally:env.close()
if __name__=='__main__':
    try:main()
    except BaseException:
        if a.output.exists():save('failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
