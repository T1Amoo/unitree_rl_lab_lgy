"""W1196 HumoSlope: explicit train / smoke / collect / evaluate entry point.

No robot access. Uses the frozen V8 PACE chain and the original deployment format.
"""
import argparse
import csv
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/w1196_v8'))
from validation import verify_inputs
from transfer import sha256, transfer_actor, resume_training


def arguments():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['smoke','train','collect','evaluate','probe'],default='smoke')
    p.add_argument('--revision',choices=['v1','v2','v3'],default='v1')
    p.add_argument('--eval-command',type=float,nargs=3)
    p.add_argument('--stage',type=int,choices=[1,2],required=True)
    p.add_argument('--pace-package',type=Path,required=True,
                   help='Directory with pace_parameters.json, pace_replay_validation.json, pace_selection.json')
    p.add_argument('--checkpoint',type=Path,help='Initialization/inference checkpoint; --resume-training restores full Stage-I training state')
    p.add_argument('--resume-training',action='store_true',help='Stage-I continuation including critic and optimizer')
    p.add_argument('--swing-fit',type=Path)
    p.add_argument('--allow-uncalibrated-smoke',action='store_true')
    p.add_argument('--num-envs',type=int,default=32)
    p.add_argument('--iterations',type=int,default=10000)
    p.add_argument('--steps',type=int,default=128,help='Smoke/collection control steps')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--eval-grade',type=float,default=10.)
    p.add_argument('--eval-profile',choices=['ridge','trough','bank_left','bank_right'],default='ridge')
    p.add_argument('--eval-speed',type=float,default=.3)
    p.add_argument('--eval-friction',type=float,default=.6)
    AppLauncher.add_app_launcher_args(p)
    return p.parse_args()


def preflight(a):
    a.resume_training=getattr(a,'resume_training',False)
    a.revision=getattr(a,'revision','v1')
    if a.revision=='v3' and (a.stage!=1 or a.mode=='collect' or a.resume_training):
        raise ValueError('V3 is baseline Stage-I adaptation; no automatic BSGA or teacher-reset resume')
    if a.resume_training and (a.mode!='train' or a.stage!=1 or a.revision!='v2' or not a.checkpoint):
        raise ValueError('Full resume requires a V2 Stage-I training checkpoint')
    a.eval_command=getattr(a,'eval_command',None)
    if a.output.exists(): raise FileExistsError(a.output)
    if a.num_envs < 1 or a.steps < 1 or a.iterations < 1: raise ValueError('Positive counts required')
    if a.mode != 'smoke' and a.allow_uncalibrated_smoke:
        raise ValueError('Uncalibrated coefficients are smoke-only')
    if a.mode in ('collect','evaluate') and not a.checkpoint:
        raise ValueError('Collection/evaluation requires an identified checkpoint')
    if a.eval_command is not None and (a.revision not in ('v2','v3') or a.mode!='evaluate' or any(not math.isfinite(v) for v in a.eval_command)):
        raise ValueError('Explicit finite command is V2 evaluation only')
    if a.mode=='collect' and a.stage!=1: raise ValueError('Collect swing calibration from Stage I')
    if not 0<=a.eval_grade<=15 or not 0<a.eval_speed<=.5 or a.eval_friction<=0:
        raise ValueError('Initial evaluation scope: 0..15 deg, speed (0,.5], positive friction')
    paths=[a.pace_package/f for f in ('pace_parameters.json','pace_replay_validation.json','pace_selection.json')]
    admission=verify_inputs(*paths)
    source=None
    if a.checkpoint:
        if not a.checkpoint.is_file(): raise FileNotFoundError(a.checkpoint)
        source=json.loads((a.checkpoint.parent/'provenance.json').read_text())
        if a.resume_training and (source.get('revision')!='v2' or source.get('humoslope_stage')!=1 or source.get('mode')!='train'):
            raise ValueError('Resume requires a matching trained Stage-I model, not an actor-only warm start')
        if source['parameters_sha256']!=admission['parameters_sha256']:
            raise ValueError('Source actor and HumoSlope must use the same frozen PACE parameters')
        if a.stage==2 and a.mode=='train' and source.get('humoslope_stage')!=1:
            raise ValueError('Stage II training requires a HumoSlope Stage-I actor')
        if a.revision=='v2' and ((a.stage==2 and a.mode=='train') or a.mode=='collect') and source.get('revision')!='v2':
            raise ValueError('V2 transition/calibration requires a V2 Stage-I actor')
        if a.revision=='v2' and ((a.stage==2 and a.mode=='train') or a.mode=='collect'):
            from revision_v2_math import REVISION_DETAIL
            if source.get('revision_detail')!=REVISION_DETAIL:
                raise ValueError('Restarted V2 requires a fresh matching Stage-I actor and calibration')
        if a.mode=='collect' and source.get('humoslope_stage')!=1:
            raise ValueError('Cannot calibrate swing from a V8 actor presented as Stage I')
        if (a.mode=='collect' or (a.stage==2 and a.mode=='train')) and source.get('mode')!='train':
            raise ValueError('A diagnostic smoke checkpoint is not an admitted Stage-I training result')
    fit=None
    if a.stage==2:
        if a.swing_fit:
            fit=json.loads(a.swing_fit.read_text())
            if (fit.get('schema')!='w1196_humoslope_swing_v1' or not fit.get('accepted')
                    or fit['pace_sha256']!=admission['parameters_sha256']
                    or fit['convention']!='hip_flexion=-joint_1_rad'):
                raise ValueError('Invalid swing calibration/provenance')
            if a.mode=='train' and (not a.checkpoint or fit['checkpoint_sha256']!=sha256(a.checkpoint)):
                raise ValueError('Fit and warm-start must use the same Stage-I checkpoint')
            if not all(math.isfinite(fit['selected'][k]) for k in ('beta0','beta1')):
                raise ValueError('Nonfinite calibration')
            if a.mode=='evaluate' and source and source.get('swing_fit_sha256')!=sha256(a.swing_fit):
                raise ValueError('Evaluation must use the checkpoint training calibration')
        elif a.mode=='smoke' and a.allow_uncalibrated_smoke:
            fit={'selected':{'beta0':.1,'beta1':.5},'diagnostic_only':True}
        else:
            raise ValueError('Stage II needs --swing-fit from successful Stage-I rollouts')
        if a.mode=='train' and not a.checkpoint:
            raise ValueError('Stage II requires --checkpoint')
    return admission, source, fit


def configure_inference(cfg,a):
    """Explicit controlled collection/eval conditions; not the training distribution."""
    cmd=cfg.commands.base_velocity
    if a.revision=='v3':
        from isaaclab.envs.mdp.commands import UniformVelocityCommand
        from isaaclab.envs.mdp.events import reset_root_state_uniform,randomize_rigid_body_material
        cmd.class_type=UniformVelocityCommand
        cfg.events.reset_base.func=reset_root_state_uniform
        cfg.events.physics_material.func=randomize_rigid_body_material
    cmd.ranges.lin_vel_x=(a.eval_speed,a.eval_speed)
    cmd.ranges.lin_vel_y=(0.,0.);cmd.ranges.ang_vel_z=(0.,0.)
    if a.eval_command is not None:
        x,y,z=a.eval_command
        cmd.ranges.lin_vel_x=(x,x);cmd.ranges.lin_vel_y=(y,y);cmd.ranges.ang_vel_z=(z,z)
    cmd.rel_standing_envs=0.;cmd.resampling_time_range=(1000.,1000.)
    cfg.events.reset_base.params['pose_range']={k:(0.,0.) for k in ('x','y','yaw')}
    cfg.events.reset_base.params['velocity_range']={k:(0.,0.) for k in ('x','y','z','roll','pitch','yaw')}
    cfg.events.reset_robot_joints.params.update(position_range=(0.,0.),velocity_range=(0.,0.))
    cfg.events.push_robot=None
    cfg.curriculum.terrain_levels=None
    generator=cfg.scene.terrain.terrain_generator
    generator.curriculum=False
    if a.mode=='collect':
        # Match evaluation's traversal budget: the 20 s training horizon would
        # censor otherwise successful slower uphill episodes before 5.25 m.
        cfg.episode_length_s=40.
        cfg.scene.terrain.max_init_terrain_level=9
        generator.sub_terrains={k:v for k,v in generator.sub_terrains.items() if k=='ridge'}
        generator.sub_terrains['ridge'].proportion=1.
    else:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.terrain import CompoundTrackCfg
        track=CompoundTrackCfg(proportion=1.,max_grade_deg=a.eval_grade,
            profile_sign=-1. if a.eval_profile=='trough' else 1.,
            bank_deg={'bank_left':3.,'bank_right':-3.}.get(a.eval_profile,0.),
            ramp_length=1.75,plateau_length=.25)
        generator.sub_terrains={'evaluation_track':track}
        generator.num_rows=generator.num_cols=1
        generator.difficulty_range=(.999,.999)
        cfg.scene.terrain.max_init_terrain_level=0
        cfg.episode_length_s=40.
        if a.revision in ('v2','v3') and a.eval_grade==0:
            cfg.episode_length_s=20.
            cfg.terminations.tile_exit=None
        for name in ('static_friction_range','dynamic_friction_range'):
            cfg.events.physics_material.params[name]=(a.eval_friction,a.eval_friction)


def export_contract(env,agent,a):
    """Preserve the proven V8 deployment contract while exporting the new actor."""
    import yaml
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import delay_randomization_contract,zero_bias_contract
    export_deploy_cfg(env,str(a.output),policy_action_clip=agent.clip_actions)
    path=a.output/'params/deploy.yaml';d=yaml.safe_load(path.read_text())
    robot=env.scene['robot'];params=env.cfg.pace_parameters;names=robot.joint_names
    for key,group in d['actuators'].items():
        group['torque_model']='dc_motor'
        group['saturation_effort']=float(robot.actuators[key]._saturation_effort)
        lag=params['joints'][key]['command_delay_steps']
        group['delay']=[lag,lag+4]
    for key,attr in [('armature','default_joint_armature'),('friction','default_joint_friction_coeff'),
                     ('dynamic_friction','default_joint_dynamic_friction_coeff'),
                     ('viscous_friction','default_joint_viscous_friction_coeff')]:
        v=getattr(robot.data,attr)[0]
        d[key]=[float(v[names.index(n)]) for n in d['joint_names']]
    d.update(pace_parameters_sha256=env.cfg.pace_parameters_sha256,
        pace_model='official_pace_dc_v0.2.0',delay_mode='command',encoder_zero_bias=False,
        command_delay_steps={n:params['joints'][n.removeprefix('joint_')]['command_delay_steps'] for n in d['joint_names']},
        command_delay_randomization=delay_randomization_contract(env.cfg),
        encoder_zero_bias_randomization=zero_bias_contract(),
        sim2sim_delay_default='fitted_nominal_without_extra',sim2sim_zero_bias_default='zero',
        torque_speed_envelope=params['torque_speed_envelope'],humoslope_stage=a.stage)
    path.write_text(yaml.safe_dump(d,sort_keys=False))


def main(a,admission,source,fit):
    import torch
    from isaaclab.utils.io import dump_yaml
    from pace_sim2real.utils import PaceDCMotor
    from rsl_rl.runners import OnPolicyRunner
    import unitree_rl_lab.tasks
    from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.body_env_cfg import HumoSlopeStage1Cfg,HumoSlopeStage2Cfg
    from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.agents import HumoSlopePPORunnerCfg
    from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.env import HumoSlopeEnv
    from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope import mdp
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.body_env_cfg import apply_pace
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
    torch.set_num_threads(1)
    cfg=(HumoSlopeStage1Cfg if a.stage==1 else HumoSlopeStage2Cfg)();agent=HumoSlopePPORunnerCfg()
    if a.revision=='v2':
        from revision_v2 import apply
        apply(cfg)
    if a.revision=='v3':
        from revision_v3 import apply
        apply(cfg)
    params=apply_pace(cfg,a.pace_package/'pace_parameters.json')
    if params['official_actuator_sha256']!=sha256(inspect.getfile(PaceDCMotor)):
        raise ValueError('Official PACE implementation differs from V8 fit')
    if fit:
        cfg.humoslope_swing_beta0=fit['selected']['beta0'];cfg.humoslope_swing_beta1=fit['selected']['beta1']
    cfg.scene.num_envs=a.num_envs;cfg.sim.device=agent.device=a.device
    cfg.seed=agent.seed=a.seed;agent.max_iterations=a.iterations
    if a.mode in ('collect','evaluate'): configure_inference(cfg,a)
    if a.mode=='smoke':
        cfg.scene.terrain.terrain_generator.num_cols=20
    a.output.mkdir(parents=True)
    def save(name,obj): (a.output/name).write_text(json.dumps(obj,indent=2)+'\n')
    save('parameter_validation_chain.json',admission)
    # New modules are not necessarily committed yet. RSL's git diff alone would
    # miss untracked source, so snapshot the executable Python sources explicitly.
    source_files=list((ROOT/'source/unitree_rl_lab').rglob('*.py'))+list((ROOT/'tools/humoslope').glob('*.py'))
    source_files.append(ROOT/'tools/w1196_v8/validation.py')
    source_manifest={}
    for file in source_files:
        relative=file.relative_to(ROOT);source_manifest[str(relative)]=sha256(file)
        target=a.output/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(file,target)
    save('source_manifest.json',source_manifest)
    for file in ('pace_parameters.json','pace_replay_validation.json','pace_selection.json'):
        shutil.copy2(a.pace_package/file,a.output/file)
    if a.swing_fit: shutil.copy2(a.swing_fit,a.output/'swing_fit.json')
    env=HumoSlopeEnv(cfg=cfg)
    try:
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        obs=wrapped.get_observations()
        assert obs['policy'].shape==(a.num_envs,705)
        assert obs['critic'].shape==(a.num_envs,1665 if a.stage==1 else 1740)
        robot=env.scene['robot']
        assert len(robot.actuators)==12 and all(type(v) is PaceDCMotor and not v.is_implicit_model for v in robot.actuators.values())
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=str(a.output),device=a.device)
        resumed=resume_training(runner,a.checkpoint) if a.resume_training else None
        transferred=transfer_actor(runner,a.checkpoint) if a.checkpoint and not a.resume_training else None
        if transferred or resumed: agent.algorithm.learning_rate=runner.alg.learning_rate
        if a.revision=='v3' and a.mode in ('train','smoke'):
            if not transferred:raise ValueError('V3 requires the validated flat actor as teacher')
            from flat_teacher import install
            teacher=install(runner,env)
            save('flat_teacher.json',dict(checkpoint_sha256=sha256(a.checkpoint),weight=teacher.weight,
                samples_per_step=teacher.samples,scope='flat lookahead and upright after settling',
                method='one auxiliary actor Adam step after each PPO update',frozen=True))
        if resumed: save('resume_verified.json',resumed)
        provenance=dict(experiment_version='humoslope',humoslope_stage=a.stage,mode=a.mode,
            revision=a.revision,revision_detail=getattr(cfg,'humoslope_revision_detail',None),seed=a.seed,num_envs=a.num_envs,parameters_sha256=cfg.pace_parameters_sha256,
            swing_fit_sha256=sha256(a.swing_fit) if a.swing_fit else None,
            transfer=transferred,training_resume=resumed,actor_dimensions=705,critic_dimensions=obs['critic'].shape[-1],
            actor_source_experiment=source.get('experiment_version') if source else None,
            actor_source_stage=source.get('humoslope_stage') if source else None,
            actor_updated_in_this_run=a.mode in ('train','smoke'),
            actor_observations_unchanged_from_v8=True,official_pace_dc=True,
            deployment_entry='deploy/start_real.sh; choose policy through common.yaml',
            formula_source='https://arxiv.org/html/2607.07830v1',
            implementation_reference_commit='09eddbe7b2b45c1219d58bf3b3a19f7f67bae8ad',
            engineering_extensions=['motion-direction gating','progress-gated priors','flat-spawn tracks',
                'retain V8 phase/history and symmetry','15 degree initial scope','friction floor 0.4'],
            not_a_paper_g1_replication=True)
        save('provenance.json',provenance)
        if a.revision=='v3':
            provenance['engineering_extensions']=['directed flat-to-ramp resets','stratified commands',
                'baseline posture and symmetry','local stance foot normals with pitch scale 0.1',
                'slope height band','terrain-specific friction','frozen flat actor consolidation']
            provenance['automatic_stage2']=False
            save('provenance.json',provenance)
        dump_yaml(str(a.output/'params/env.yaml'),cfg);dump_yaml(str(a.output/'params/agent.yaml'),agent)
        export_contract(env,agent,a)
        if a.mode=='train':
            remaining=a.iterations-runner.current_learning_iteration
            if remaining<=0: raise ValueError('Target iterations already reached')
            runner.learn(num_learning_iterations=remaining,init_at_random_ep_len=True)
            save('completed.json',{'iteration':runner.current_learning_iteration})
        else:
            runner.eval_mode()
            if a.mode=='collect': collect(wrapped,runner,a,mdp,save)
            elif a.mode=='evaluate':
                if a.revision in ('v2','v3'):
                    from evaluation_v2 import evaluate as evaluate_revision
                    evaluate_revision(wrapped,runner,a,save)
                else: evaluate(wrapped,runner,a,save)
            elif a.mode=='probe': probe(wrapped,runner,a,save)
            else:
                from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.symmetry import compute_symmetric_states
                augmented,_=compute_symmetric_states(obs=obs)
                assert augmented['policy'].shape[0]==2*a.num_envs
                for _ in range(a.steps):
                    with torch.inference_mode(): action=runner.alg.policy.act_inference(obs)
                    obs,reward,done,info=wrapped.step(action)
                # Exercise PPO/critic/symmetry integration in exactly one update.
                runner.learn(num_learning_iterations=1,init_at_random_ep_len=False)
                assert all(torch.isfinite(v).all() for v in runner.alg.policy.state_dict().values())
                # Partial reset: other environments' derivative and delay state stays intact.
                with torch.inference_mode():
                    mdp.state(env);age=env._hs_age.clone();delay=env.pace_extra_delay.clone()
                    if a.revision=='v2': cycle_count=env._hs_v2_cycle_owner.buffer.count.clone()
                    env._reset_idx(torch.tensor([0],device=env.device))
                assert env._hs_age[0]==0
                if a.revision=='v2':
                    assert env._hs_v2_cycle_owner.buffer.count[0]==0
                    torch.testing.assert_close(env._hs_v2_cycle_owner.buffer.count[1:],cycle_count[1:])
                torch.testing.assert_close(env._hs_age[1:],age[1:])
                torch.testing.assert_close(env.pace_extra_delay[1:],delay[1:])
                save('smoke_pass.json',dict(stage=a.stage,steps=a.steps,ppo_updates=1,
                    observations_finite=True,official_pace=True,partial_reset_isolated=True,
                    actor705=True,critic=1665 if a.stage==1 else 1740,
                    calibrated=not bool(fit and fit.get('diagnostic_only'))))
        # Same export API as the existing Isaac/RSL stack; no new real-robot launcher.
        from isaaclab_rl.rsl_rl import export_policy_as_jit,export_policy_as_onnx
        export_policy_as_jit(runner.alg.policy,normalizer=runner.alg.policy.actor_obs_normalizer,
                             path=str(a.output/'exported'),filename='policy.pt')
        export_policy_as_onnx(runner.alg.policy,normalizer=runner.alg.policy.actor_obs_normalizer,
                              path=str(a.output/'exported'),filename='policy.onnx')
    finally:
        if 'runner' in locals() and runner.writer: runner.writer.close()
        env.close()


def probe(wrapped,runner,a,save):
    """Diagnostic frozen actor in the unmodified training reset/randomization distribution."""
    import torch
    env=wrapped.unwrapped;obs=wrapped.get_observations()
    counts=torch.zeros(env.num_envs,device=env.device)
    first=torch.full_like(counts,a.steps)
    for step in range(a.steps):
        with torch.inference_mode(): action=runner.alg.policy.act_inference(obs)
        obs,_,done,_=wrapped.step(action)
        first=torch.where(done.bool() & (counts==0),step+1,first)
        counts+=done
    save('probe.json',dict(mode='probe',checkpoint=str(a.checkpoint),steps=a.steps,
        num_envs=env.num_envs,first_episode_steps=first.cpu().tolist(),
        resets=counts.cpu().tolist(),mean_first_episode_s=float(first.mean()*env.step_dt),
        survived_fraction=float((counts==0).float().mean()),ppo_updates=0))


def collect(wrapped,runner,a,mdp,save):
    import torch
    env=wrapped.unwrapped;obs=wrapped.get_observations();rows=[]
    pending=[[] for _ in range(env.num_envs)]
    qualified=[False]*env.num_envs;episodes=[0]*env.num_envs;success_count=0
    for step in range(a.steps):
        with torch.inference_mode(): action=runner.alg.policy.act_inference(obs)
        obs,_,done,_=wrapped.step(action);s=mdp.state(env)
        values=torch.cat((s.command,s.grade[:,None],s.progress[:,None],
            torch.acos((-s.robot.data.projected_gravity_b[:,2]).clamp(-1,1))[:,None],
            s.plane.valid[:,None],-s.robot.data.joint_pos[:,s.hip_ids],s.magnitude),dim=1).cpu().tolist()
        for i,v in enumerate(values):
            if not done[i] and env.episode_length_buf[i]>100 and not qualified[i]:
                pending[i].append([step,i,episodes[i],int(env.episode_length_buf[i]),*v])
            pos=env._hs_terminal_position[i] if done[i] else s.robot.data.root_pos_w[i]
            if pos[0]-env.scene.env_origins[i,0]>=5.25 and not qualified[i]:
                rows.extend(pending[i]);pending[i]=[];qualified[i]=True;success_count+=1
            if done[i]:
                pending[i]=[];qualified[i]=False;episodes[i]+=1
    path=a.output/'rollout.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['step','env_id','episode_id','episode_step','command_x','command_y','command_yaw',
            'grade_rad','progress_ratio','tilt_rad','plane_valid','hip_flexion_R','hip_flexion_L','force_R','force_L']);w.writerows(rows)
    save('rollout.json',dict(stage=1,checkpoint_sha256=sha256(a.checkpoint),
        pace_sha256=env.cfg.pace_parameters_sha256,csv_sha256=sha256(path),rows=len(rows),
        successful_episodes=success_count,success_distance_m=5.25,
        source='simulation; heading zero, forward command, no pushes'))


def evaluate(wrapped,runner,a,save):
    import torch
    from evaluation import summarize
    env=wrapped.unwrapped;obs=wrapped.get_observations();n=env.num_envs
    start=env.scene['robot'].data.root_pos_w[:,0].clone()
    maximum=torch.zeros(n,device=env.device);error=torch.zeros_like(maximum)
    joint_error=torch.zeros_like(maximum);tilt_error=torch.zeros_like(maximum)
    yaw_error=torch.zeros_like(maximum);energy=torch.zeros_like(maximum)
    knee_peak=torch.zeros_like(maximum);clipped=torch.zeros_like(maximum)
    diagnostic_samples=torch.zeros_like(maximum)
    knee_ids,_=env.scene['robot'].find_joints(['joint_R4','joint_L4'],preserve_order=True)
    mass=env._hs_masses.sum(-1)
    finished=torch.zeros(n,dtype=torch.bool,device=env.device);trials=[]
    for step in range(math.ceil(env.cfg.episode_length_s/env.step_dt)):
        with torch.inference_mode(): action=runner.alg.policy.act_inference(obs)
        obs,_,done,_=wrapped.step(action)
        robot=env.scene['robot']
        position=torch.where(done.bool(),env._hs_terminal_position[:,0],robot.data.root_pos_w[:,0])
        velocity=torch.where(done.bool(),env._hs_terminal_velocity[:,0],robot.data.root_lin_vel_w[:,0])
        maximum=torch.where(finished,maximum,torch.maximum(maximum,position-start))
        error+=(velocity-a.eval_speed).square()*(~finished)
        # Exclude auto-reset samples from diagnostics; terminal position/velocity
        # above are separately retained before reset by HumoSlopeEnv.
        valid=(~finished)&(~done.bool())
        diagnostic_samples+=valid
        joint_error+=(robot.data.joint_pos-robot.data.joint_pos_target).square().mean(-1)*valid
        omega=robot.data.root_ang_vel_b;gravity=robot.data.projected_gravity_b
        vertical=-(omega*gravity).sum(-1)
        tilt_error+=(omega.square().sum(-1)-vertical.square()).clamp_min(0)*valid
        yaw_error+=vertical.square()*valid
        energy+=(robot.data.applied_torque*robot.data.joint_vel).abs().sum(-1)*env.step_dt*valid
        knee_peak=torch.maximum(knee_peak,robot.data.applied_torque[:,knee_ids].abs().amax(-1)*valid)
        saturation=torch.cat([(v.computed_effort-v.applied_effort).abs()>1e-4 for v in robot.actuators.values()],-1)
        clipped+=saturation.float().mean(-1)*valid
        success=maximum>=5.25
        end=(success|done.bool()) & ~finished
        if step==math.ceil(env.cfg.episode_length_s/env.step_dt)-1: end |= ~finished
        for i in torch.nonzero(end).flatten().tolist():
            trials.append(dict(env_id=i,success=bool(success[i]),max_distance_m=float(maximum[i]),
                elapsed_s=(step+1)*env.step_dt,velocity_error_sq_sum=float(error[i]),samples=step+1,
                joint_rmse_deg=float(torch.sqrt(joint_error[i]/diagnostic_samples[i].clamp_min(1))*180/math.pi),
                tilt_omega_rms=float(torch.sqrt(tilt_error[i]/diagnostic_samples[i].clamp_min(1))),
                yaw_tracking_rmse=float(torch.sqrt(yaw_error[i]/diagnostic_samples[i].clamp_min(1))),
                peak_knee_torque_nm=float(knee_peak[i]),
                torque_clipping_fraction=float(clipped[i]/diagnostic_samples[i].clamp_min(1)),
                forward_distance_m=float(position[i]-start[i]),
                cot=float(energy[i]/(mass[i]*9.81*(position[i]-start[i]))) if position[i]-start[i]>.1 else None,
                diagnostic_samples=int(diagnostic_samples[i])))
        finished |= end
        if finished.all(): break
    report=summarize(trials)
    report.update(grade_deg=a.eval_grade,profile=a.eval_profile,command_speed=a.eval_speed,
        friction=a.eval_friction,success_distance_m=5.25,seed=a.seed,
        held_out_ramp_length_m=1.75,training_ramp_length_range_m=[1.,1.5],
        note='W1196 12m held-out segment length, first episode per env; not the paper 35m benchmark.')
    save('evaluation.json',report)


if __name__=='__main__':
    a=arguments();admission,source,fit=preflight(a)
    from isaaclab.app import AppLauncher
    app=AppLauncher(a).app
    try:
        main(a,admission,source,fit)
    except BaseException:
        error=traceback.format_exc();print(error,flush=True)
        if a.output.exists(): (a.output/'failure.json').write_text(json.dumps({'error':error},indent=2))
        app.close()
        raise SystemExit(1)
    else:
        print('[HUMOSLOPE COMPLETE]',flush=True)
        app.close()
