"""V8 scratch trainer: new PACE dynamics/curve and both symmetry mechanisms restored."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parameters',type=Path,required=True)
p.add_argument('--validation',type=Path,required=True)
p.add_argument('--selection',type=Path,required=True)
p.add_argument('--num_envs',type=int,default=4096)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--max_iterations',type=int,default=100000)
p.add_argument('--until-stopped',action='store_true',
               help='Continue V14 PPO across successive milestones until the operator stops training')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--v17-align-feet', action='store_true', help='Resume V17 54500 with bidirectional straight foot and heading training')
p.add_argument('--v17-heading-gain', type=float, help='Resume an aligned V17 checkpoint changing only heading-command stiffness')
p.add_argument('--v17-millisecond', action='store_true', help='1 ms physics and dedicated counterbalanced ankle latency pairs')
p.add_argument('--v17', action='store_true', help='V17 sole clearance, paired delays and open-loop straight commands')
v14_mode=p.add_mutually_exclusive_group()
v14_mode.add_argument('--v14-scratch',action='store_true',help='V14 flat walking from a random policy with side-pooled PACE fits')
v14_mode.add_argument('--v14-resume',action='store_true',help='Continue the same V14 flat walking experiment from its full PPO checkpoint')
p.add_argument('--v14-marching', action='store_true', help='Train the V14 always-clocked walking expert on paired PACE')
p.add_argument('--v14-j6-only-zero-bias', action='store_true',
               help='Apply episode encoder zero bias only to L6 and R6 at the configured degree range')
p.add_argument('--v14-joint-zero-bias-deg', type=float, choices=(0.5,1.0),
               help='Extend episode encoder zero bias to the ten non-J5 joints; left/right J5 keep their original range')
p.add_argument('--v14-heading-command', action='store_true', help='Train marching with LeggedLab heading feedback')
p.add_argument('--v14-walking-reward-profile', choices=('directional_clearance', 'directional_clearance_lateral_gap',
                                                       'directional_clearance_lateral_gap4', 'directional_clearance_lateral025_gap3',
                                                       'directional_clearance_lateral025_ramp3to2'),
               help='V14 directional tracking, optional sole clearance and profile-specific sidestep range')
p.add_argument('--v14-delay-profile', choices=('per_joint', 'colleague'),
               help='V14 episode delay sampling: new runs default to per_joint; resumes inherit the source unless explicitly changed')
p.add_argument('--diagnostic',action='store_true')
p.add_argument('--checkpoint',type=Path,help='Resume model, optimizer and adaptive learning rate; V11 defaults to V8 flat model_75000.pt')
p.add_argument('--flat-only',action='store_true',help='Keep only the original flat terrain tiles')
p.add_argument('--v8-stand-pose',action='store_true',help='Flat V8 continuation: only small commands gate phase and add a default-pose cost')
p.add_argument('--v8-76600-trial', choices=('control', 'balanced'),
               help='Continue from the original stand-pose 76600 or a checkpoint of the same sampling arm')
p.add_argument('--v8-six-stop',action='store_true',help='Train stops in six command directions')
p.add_argument('--v8-six-stop-long-cruise',action='store_true',help='Use 3.0–4.5 s first moves for all six-direction scripted stops')
p.add_argument('--v8-forward-cruise',action='store_true',help='Add independent 10–15 s pure forward samples and steady gait-cycle speed deficit')
p.add_argument('--v8-straight-stop',action='store_true',help='V8 quiet walking with straight heading and start/stop training')
p.add_argument('--v8-quiet-walk',action='store_true',help='75000 continuation with 0.4 s stop blending and quiet double support')
p.add_argument('--v8-stand-push',action='store_true',help='Resume V8 stand-pose 76600 with standing-only external forces and recovery')
p.add_argument('--v8-pull-recovery',action='store_true',help='V8 76600 walking with stationary-only pulls and step/release objectives')
p.add_argument('--v8-pull-velocity', '--v8-pull-velocity3', dest='v8_pull_velocity_std',
               nargs='?', type=float, const=0.5, metavar='STD_MPS',
               help='Resume the V8 pull task from 76600 with a planar velocity kernel width (default 0.5 m/s)')
p.add_argument('--v8-standing-velocity-kick', action='store_true',
               help='Apply the usual interval velocity increment on zero commands as well as moving commands')
p.add_argument('--v8-strict-standing-pose', action='store_true',
               help='Remove the quiet standing joint-angle deadband in the V8 pull task')
p.add_argument('--v8-pull-velocity-weight', type=float,
               help='Planar velocity tracking weight for --v8-pull-velocity (default 3)')
p.add_argument('--v8-pull-lateral-std', type=float, metavar='STD_Y_MPS',
               help='Use a separate lateral kernel width for --v8-pull-velocity')
p.add_argument('--v8-recovery-step',action='store_true',help='V8 single-policy flat continuation with balance-dependent standing and foot placement costs')
p.add_argument('--v8-stand-yaw',action='store_true',help='Resume flat V8 with low-command phase gating and two-cycle net heading error')
p.add_argument('--speed-06',action='store_true',help='Opt-in gated flat 0.50/0.55/0.60 continuation')
p.add_argument('--speed-smoke',action='store_true',help='1500 inference steps to verify speed command/reset/runtime; no PPO updates')
p.add_argument('--v9-scratch',action='store_true',help='Scratch flat 0.6 m/s training with fixed 0.5 s gait; no speed gate')
p.add_argument('--v10-scratch',action='store_true',help='Scratch periodic running gait targeting 0.6 m/s')
p.add_argument('--v12-running', action='store_true', help='Train all-direction foot clearance and forward running cadence from scratch')
p.add_argument('--v12-step-transfer', action='store_true', help='Use per-foot sole clearance and single-support loading for V12; --checkpoint resumes V12')
p.add_argument('--v12-fixed-period', action='store_true', help='Keep the V12 gait period at 0.50 s for all commands')
p.add_argument('--v13-fixed-period', action='store_true', help='Train V13 with step transfer and a fixed 0.50 s gait clock, optionally from a checkpoint')
p.add_argument('--v13-sole-load', action='store_true', help='Reward per-contact sole load sharing in V13 loaded midstance')
p.add_argument('--v13-sole-penalty', action='store_true', help='Direct cost for incomplete support on each loaded foot')
p.add_argument('--v13-step-quality', action='store_true', help='V13 per-foot landing direction, step load coverage and half-cycle symmetry')
p.add_argument('--v13-midstance-sole', action='store_true', help='Continue V13 forward balance with loaded midstance sole edge leveling')
p.add_argument('--v13-forward-balance', action='store_true', help='Add sustained foot-angle and forward catch-placement costs during V13 fast straight cruise')
p.add_argument('--v13-forward-recovery', action='store_true', help='Use the V13 fixed clock, simulated pitch pulses and contact-based forward recovery objective')
p.add_argument('--v10-forward-transitions',action='store_true',help='Script starts/stops and use phase-aware straight posture, foot heading and substep contact scoring')
p.add_argument('--v10-posture-source',type=Path,help='V10 posture repair: restore actor/critic from this V10 checkpoint, fresh optimizer and explicit posture constraints')
p.add_argument('--v10-posture-repair',action='store_true',help='Enable phase knee/cycle posture constraints, including when V10 starts from random initialization')
p.add_argument('--humo-v4-package',type=Path,help='Verified colleague 91600 package for actor-only PACE adaptation')
p.add_argument('--humo-v4-warmup',type=int,default=200,help='Critic-only initial updates for Humo V4')
p.add_argument('--v11-rough',action='store_true',help='V8 continuation on scaled IsaacLab standard rough terrains')
p.add_argument('--v11-forward-max',type=float,choices=[.3,.5],default=.5)
p.add_argument('--yaw-cycle-repair',action='store_true',help='V10/V11: unify heading rate and penalize two-cycle net yaw error')
p.add_argument('--joint-friction-dr',action='store_true',help='V10/V11: episode-fixed independent joint dry/viscous friction at 0.8-1.2 times PACE nominal')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.until_stopped and (not a.v14_resume or a.max_iterations < 2):
    p.error('--until-stopped requires --v14-resume and --max_iterations >= 2')
if a.v13_sole_penalty:
    a.v13_step_quality = True
if a.v13_step_quality:
    a.v13_sole_load = True
if a.v13_sole_load:
    a.v13_midstance_sole = True
if a.v13_midstance_sole:
    a.v13_forward_balance = True
if a.v13_forward_balance:
    a.v13_forward_recovery = True
if a.v13_forward_recovery:
    a.v13_fixed_period = True
if a.v13_fixed_period:
    a.v12_running = a.v12_step_transfer = a.v12_fixed_period = True
if a.v12_step_transfer and not a.v12_running:
    p.error('--v12-step-transfer requires --v12-running')
if a.v12_fixed_period and not a.v12_running:
    p.error('--v12-fixed-period requires --v12-running')
if a.v12_running:
    a.v10_scratch = a.v10_posture_repair = a.v10_forward_transitions = True
if a.v8_pull_lateral_std is not None and (a.v8_pull_velocity_std is None or
        not math.isfinite(a.v8_pull_lateral_std) or a.v8_pull_lateral_std <= 0):
    p.error('--v8-pull-lateral-std requires --v8-pull-velocity and a positive finite lateral width')
if a.v8_pull_velocity_weight is None:
    a.v8_pull_velocity_weight = 3.0
elif a.v8_pull_velocity_std is None or not math.isfinite(a.v8_pull_velocity_weight) or a.v8_pull_velocity_weight <= 0:
    p.error('--v8-pull-velocity-weight requires --v8-pull-velocity and a positive finite weight')
if a.v8_pull_velocity_std is not None:
    if not math.isfinite(a.v8_pull_velocity_std) or a.v8_pull_velocity_std <= 0:
        p.error('--v8-pull-velocity requires a positive finite kernel width')
    a.v8_pull_recovery = True
if a.v8_standing_velocity_kick and not a.v8_pull_recovery:
    p.error('--v8-standing-velocity-kick requires the V8 pull task')
if a.v8_strict_standing_pose and not a.v8_pull_recovery:
    p.error('--v8-strict-standing-pose requires the V8 pull task')
if a.v8_forward_cruise:
    a.v8_six_stop_long_cruise = True
if a.v8_six_stop_long_cruise:
    a.v8_six_stop = True
if a.v8_six_stop:
    a.v8_straight_stop = True
if a.v8_straight_stop:
    a.v8_quiet_walk = True
if a.v8_quiet_walk:
    if a.v8_stand_push or a.v8_pull_recovery or a.v8_recovery_step or a.v8_stand_yaw:
        p.error('--v8-quiet-walk uses the original flat walking task')
    a.v8_stand_pose = True
if a.v8_pull_recovery:
    a.v8_recovery_step = True
if a.v8_recovery_step:
    a.v8_stand_pose = a.v8_stand_push = True
if a.v8_stand_push and not a.v8_stand_pose:
    p.error('--v8-stand-push requires --v8-stand-pose')
if a.v8_stand_pose and a.v8_stand_yaw:
    p.error('Choose one V8 standing variant')
if a.v8_76600_trial:
    if a.v8_quiet_walk or a.v8_stand_yaw or a.v8_stand_push or a.diagnostic:
        p.error('--v8-76600-trial requires the original stand-pose objectives')
    a.v8_stand_pose = True
standing_variant = 'stand_pose' if a.v8_stand_pose else 'stand_yaw' if a.v8_stand_yaw else None
if a.v8_stand_push:
    standing_variant = 'recovery_step' if a.v8_recovery_step else 'stand_push'
if a.v8_pull_recovery:
    standing_variant = f'standing_pull_velocity{a.v8_pull_velocity_weight:g}' if a.v8_pull_velocity_std else 'standing_pull_only'
    if a.v8_pull_velocity_std and a.v8_pull_velocity_std != 0.5:
        standing_variant += f'_std{a.v8_pull_velocity_std:g}'
    if a.v8_pull_lateral_std is not None:
        standing_variant += f'_y{a.v8_pull_lateral_std:g}'
    if a.v8_strict_standing_pose:
        standing_variant += '_strict_pose'
    if a.v8_standing_velocity_kick:
        standing_variant += '_kick'
if a.v8_quiet_walk:
    standing_variant = 'straight_stop' if a.v8_straight_stop else 'quiet_walk'
    if a.v8_six_stop:
        standing_variant = 'six_stop_long_cruise' if a.v8_six_stop_long_cruise else 'six_stop'
if a.v8_forward_cruise:
    standing_variant = 'forward_cruise'
if standing_variant and (not a.flat_only or not a.checkpoint or a.speed_06 or a.v10_scratch
                       or a.v9_scratch or a.humo_v4_package or a.v11_rough or a.yaw_cycle_repair or a.joint_friction_dr):
    p.error('V8 standing requires a flat V8 checkpoint continuation')
if a.v11_rough and a.checkpoint is None:
    a.checkpoint=Path(__file__).resolve().parents[2]/'logs/rsl_rl/w1196_v8_flat_local/2026-11-10_17-16-48_from20000_2048_seed42/model_75000.pt'
if (a.yaw_cycle_repair or a.joint_friction_dr) and not (a.v10_scratch or a.v11_rough):
    p.error('Yaw/friction repair is opt-in for V10 or V11 only')
if a.v10_forward_transitions and (not a.v10_scratch or not a.v10_posture_repair or a.v10_posture_source):
    p.error('--v10-forward-transitions requires scratch and posture repair without a warm start')
if a.v10_posture_source and not a.v10_scratch:p.error('--v10-posture-source requires --v10-scratch base configuration')
if a.v10_posture_repair and not a.v10_scratch:p.error('--v10-posture-repair requires --v10-scratch')
if a.v11_forward_max!=.5 and not a.v11_rough:p.error('--v11-forward-max requires --v11-rough')
if a.speed_06 and not (a.checkpoint and a.flat_only):p.error('--speed-06 requires --checkpoint and --flat-only')
if a.speed_smoke and not a.speed_06:p.error('--speed-smoke requires --speed-06')
if a.v9_scratch and (a.checkpoint or a.speed_06 or not a.flat_only):
    p.error('--v9-scratch requires --flat-only and forbids checkpoint/speed-06 continuation')
if a.v10_scratch and ((a.checkpoint and not a.v12_step_transfer) or a.speed_06 or a.v9_scratch or not a.flat_only):
    p.error('--v10-scratch requires --flat-only and forbids checkpoint/speed-06/v9')
if a.humo_v4_package and (a.checkpoint or a.speed_06 or a.v9_scratch or a.v10_scratch or a.flat_only):
    p.error('Humo V4 uses the colleague terrain/rewards and its verified exported actor')
if a.humo_v4_warmup<0:p.error('Warmup must be nonnegative')
if a.v11_rough and (not a.checkpoint or a.flat_only or a.speed_06 or a.v9_scratch or a.v10_scratch or a.humo_v4_package):
    p.error('V11 requires a V8 checkpoint and standard rough terrain; incompatible with other experiment flags')
a.experiment_version='v8';a.randomization_profile='colleague';a.symmetry_mode='full'
if a.v9_scratch:a.experiment_version='v9'
if a.v10_scratch:a.experiment_version='v12' if a.v12_running else 'v10'
if a.v13_fixed_period:a.experiment_version='v13'
if a.humo_v4_package:a.experiment_version='humo_v4'
if a.v11_rough:a.experiment_version='v11'
v14 = a.v14_scratch or a.v14_resume
if a.v14_heading_command and not (v14 and a.v14_marching):
    p.error('--v14-heading-command requires V14 marching')
if a.v14_walking_reward_profile and not (v14 and a.v14_marching):
    p.error('--v14-walking-reward-profile requires V14 marching')
if a.v14_j6_only_zero_bias and not v14:
    p.error('--v14-j6-only-zero-bias applies only to V14')
j6_only_bias = False
if a.v14_joint_zero_bias_deg is not None and not v14:
    p.error('--v14-joint-zero-bias-deg applies only to V14')
other_joint_bias_deg = None
if a.v14_marching and not v14:
    p.error('--v14-marching requires --v14-scratch or --v14-resume')
if a.v14_delay_profile is not None and not v14:
    p.error('--v14-delay-profile requires --v14-scratch or --v14-resume')
if v14:
    if a.v14_scratch and a.checkpoint:
        p.error('--v14-scratch starts from random weights')
    if a.v14_resume and not a.checkpoint:
        p.error('--v14-resume needs a complete V14 checkpoint')
    incompatible = (a.diagnostic, standing_variant, a.speed_06, a.v9_scratch,
                    a.v10_scratch, a.v11_rough, a.humo_v4_package, a.yaw_cycle_repair, a.joint_friction_dr)
    if any(incompatible):
        p.error('V14 uses paired-fit flat walking with the original V14 configuration')
    a.flat_only = True
    a.experiment_version='v14'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from w1196_v14.resume import (
        LATERAL_GAP3_PROFILE, LATERAL_GAP4_PROFILE, LATERAL_PROFILE, LATERAL_RAMP_PROFILE,
        configure_heading, heading_enabled, configure_walking_rewards, resolve_bias_degrees, resolve_delay_profile, resolve_j6_only, resolve_walking_reward_profile)
    walking_reward_profile = resolve_walking_reward_profile(
        a.checkpoint.parent if a.checkpoint else None, a.v14_walking_reward_profile)
    other_joint_bias_deg = resolve_bias_degrees(a.checkpoint, a.v14_joint_zero_bias_deg)
    j6_only_bias = resolve_j6_only(a.checkpoint.parent if a.checkpoint else None, a.v14_j6_only_zero_bias)
    if j6_only_bias and other_joint_bias_deg is None:
        p.error('The J6-only profile needs a parent J6 range or --v14-joint-zero-bias-deg')
    a.randomization_profile = resolve_delay_profile(a.checkpoint, a.v14_delay_profile)
if a.v17_align_feet and not (a.v17 and a.v17_millisecond):
    p.error('--v17-align-feet requires the millisecond V17 recipe')
if a.v17_heading_gain is not None and not (a.v17_align_feet and math.isfinite(a.v17_heading_gain) and a.v17_heading_gain > 0):
    p.error('--v17-heading-gain requires aligned V17 and a positive finite gain')
if a.v17_millisecond and not a.v17:
    p.error('--v17-millisecond requires --v17')
if a.v17:
    if not (a.v14_resume and a.v14_marching and a.v14_heading_command and j6_only_bias
            and a.randomization_profile == 'per_joint' and walking_reward_profile == LATERAL_RAMP_PROFILE):
        p.error('V17 requires V14 marching, heading, sole gap ramp, per-joint delay and J6-only bias')
    parent_hash = ('9ae2848fdeb4e33cbe7bfbd9140b364d85837af06f945d5a4720a71a3a8293ea' if a.v17_align_feet else
                   '249ef832fdd3e670de1aa54051f510b2c1fc87005908be54d074c651fa142acd')
    if a.v17_heading_gain is not None:
        source_metadata = json.loads((a.checkpoint.parent / 'provenance.json').read_text())
        if source_metadata.get('experiment_variant') != 'straight_foot_alignment' or source_metadata.get('experiment_version') != 'v17':
            p.error('Heading continuation requires a V17 bidirectional foot-alignment parent')
    elif hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() != parent_hash:
        p.error('Parent checkpoint does not match the selected V17 training recipe')
    a.experiment_version='v17'
if a.output.exists():raise FileExistsError(a.output)
from validation import verify_inputs
admission=verify_inputs(a.parameters,a.validation,a.selection,diagnostic=a.diagnostic,paired=v14)
app=AppLauncher(a).app
import gymnasium as gym
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
from pace_sim2real.utils import PaceDCMotor
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import verify_objectives,delay_randomization_contract,zero_bias_contract,zero_bias_event,configure_randomization
from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.body_env_cfg import W1196V8EnvCfg,apply_pace
from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.agents import W1196V8PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.agents import configure_symmetry
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.agents import W1196V2PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True


def save(name,data):
    (a.output/name).write_text(json.dumps(data,indent=2)+'\n')


def main():
    a.output.mkdir(parents=True,exist_ok=False)
    cfg=W1196V8EnvCfg();agent=W1196V8PPORunnerCfg()
    reference=W1196V2PPORunnerCfg()
    configure_randomization(cfg,a.randomization_profile);configure_symmetry(agent,'full')
    if other_joint_bias_deg is not None:
        cfg.events.joint_zero_bias = zero_bias_event(other_joint_bias_deg, j6_only=j6_only_bias)
    calibration_contract = zero_bias_contract(other_joint_bias_deg, j6_only=j6_only_bias)
    params=apply_pace(cfg,a.parameters);assert verify_objectives(cfg, other_joint_bias_deg, j6_only=j6_only_bias)
    if not a.diagnostic:
        assert params['official_actuator_sha256']==hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest()
        assert not params.get('diagnostic_only',False)
    assert agent.policy.to_dict()==reference.policy.to_dict()
    normalized_algorithm=agent.algorithm.copy()
    normalized_algorithm.symmetry_cfg=reference.algorithm.symmetry_cfg
    assert normalized_algorithm.to_dict()==reference.algorithm.to_dict()
    if a.symmetry_mode=='off':assert agent.algorithm.symmetry_cfg is None
    else:assert agent.algorithm.to_dict()==reference.algorithm.to_dict()
    for field in ('num_steps_per_env','clip_actions','obs_groups','save_interval'):assert getattr(agent,field)==getattr(reference,field)
    cfg.scene.num_envs=a.num_envs;cfg.seed=agent.seed=a.seed;cfg.sim.device=agent.device=a.device
    agent.max_iterations=a.max_iterations
    if v14:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.configuration import W1196V14PPORunnerCfg, configure as configure_v14
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.exploration import bound_exploration
        agent = W1196V14PPORunnerCfg(seed=a.seed, device=a.device, max_iterations=a.max_iterations)
        if a.v14_marching:
            from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.marching import configure as configure_v14
        v14_contract = configure_v14(cfg)
        configure_walking_rewards(cfg, v14_contract, walking_reward_profile)
        if heading_enabled(a.checkpoint.parent if a.checkpoint else None, a.v14_heading_command):
            configure_heading(cfg.commands.base_velocity)
            if a.v17_heading_gain is not None:
                cfg.commands.base_velocity.heading_control_stiffness = a.v17_heading_gain
            v14_contract["heading_command"] = True
        if other_joint_bias_deg is not None:
            v14_contract['other_joint_bias_deg'] = other_joint_bias_deg
        if j6_only_bias:
            v14_contract['j6_only_zero_bias'] = True
        v14_contract['delay_profile'] = a.randomization_profile
        v14_contract['exploration_std'] = dict(initial=agent.policy.init_noise_std,
            bounds=agent.exploration_std_bounds, units='normalized action', projection='each optimizer step')
        agent.run_name = (f'resume_{a.checkpoint.stem}_seed{a.seed}' if a.v14_resume
                          else f'scratch_paired_pace_seed{a.seed}')
        if a.v14_marching:
            agent.experiment_name = 'w1196_v14_marching'
            agent.run_name += '_marching'
        save('v14_contract.json', v14_contract)
    if a.v11_rough:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from w1196_v11.configuration import configure
        v11_contract=configure(cfg,forward_max=a.v11_forward_max,source_checkpoint=a.checkpoint.name)
        agent.experiment_name='w1196_v11_standard_rough'
        agent.run_name=f'from_v8flat_{a.checkpoint.stem}_seed{a.seed}'
        save('v11_contract.json',v11_contract)
        from w1196_v11.validation import verify_terrain
        save('terrain_geometry_verified.json',verify_terrain(cfg))
        gym.register(id='Unitree-W1196-Velocity-V11-PACE-DC',
            entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',disable_env_checker=True)
    if a.humo_v4_package:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from humoslope_v4.adaptation import verify_package,configure_agent
        verify_package(a.humo_v4_package)
        configure_agent(agent)
        gym.register(id='Unitree-W1196-Velocity-HUMO_V4-PACE-DC',
            entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',disable_env_checker=True)
    if a.v9_scratch:
        agent.experiment_name='w1196_v9_flat_speed06'
        agent.run_name='scratch_gait05_seed42'
    if a.v10_scratch:
        agent.experiment_name='w1196_v10_running'
        agent.run_name=f'scratch_running_seed{a.seed}'
        agent.policy.init_noise_std=.3
    if a.flat_only and not v14:
        assert a.checkpoint is not None or a.v9_scratch or a.v10_scratch, 'Flat V8 control must resume a frozen checkpoint'
        before=cfg.copy()
        flat=cfg.scene.terrain.terrain_generator.sub_terrains['flat'].copy()
        flat.proportion=1.0
        cfg.scene.terrain.terrain_generator.sub_terrains={'flat':flat}
        normalized=cfg.copy()
        normalized.scene.terrain.terrain_generator.sub_terrains=before.scene.terrain.terrain_generator.sub_terrains
        assert normalized.to_dict()==before.to_dict(), 'Unexpected non-terrain change'
    speed_contract=None
    if a.v8_76600_trial:
        standing_variant_name = 'stand_pose_' + a.v8_76600_trial + '_76600'
    else:
        standing_variant_name = standing_variant
    if standing_variant:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from w1196_v8.standing import configure as configure_standing, verify as verify_standing
        stand_contract=configure_standing(cfg, nominal_pose=a.v8_stand_pose)
        if a.v8_recovery_step:
            from w1196_v8.recovery_step import configure as configure_recovery
            stand_contract['recovery_step'] = configure_recovery(cfg)
            stand_contract['standing_pose_metric'] = '12 joint L1 beyond deadband, scaled by measured balance'
            if a.v8_pull_recovery:
                from w1196_v8.pull_recovery import configure as configure_pull
                configure_pull(cfg, stand_contract, standing_velocity_kick=a.v8_standing_velocity_kick)
                if a.v8_pull_velocity_std:
                    term = cfg.rewards.track_lin_vel_xy
                    term.weight = a.v8_pull_velocity_weight
                    term.params['std'] = a.v8_pull_velocity_std
                    stand_contract['track_lin_vel_xy'] = dict(weight=term.weight, std_mps=term.params['std'])
                    if a.v8_pull_lateral_std is not None:
                        term.params['std_y'] = a.v8_pull_lateral_std
                        stand_contract['track_lin_vel_xy']['std_y_mps'] = a.v8_pull_lateral_std
                stand_contract['standing_pose_metric'] = '12 joint L1 beyond deadband; restoration timed from sustained force release'
                if a.v8_strict_standing_pose:
                    cfg.rewards.standing_joint_pos.params['deadband'] = 0.0
                    stand_contract['recovery_step']['pose_deadband_rad'] = 0.0
                    stand_contract['standing_pose_metric'] = '12 joint L1 from exact defaults; restoration timed from sustained force release'
        elif a.v8_stand_push:
            from w1196_v8.standing_push import configure as configure_push
            stand_contract['standing_push'] = configure_push(cfg)
        if a.v8_quiet_walk:
            from w1196_v8.quiet_walk import configure as configure_quiet, verify as verify_standing
            configure_quiet(cfg, agent, stand_contract)
            if a.v8_straight_stop:
                from w1196_v8.straight_stop import configure, verify as verify_standing
                configure(cfg, stand_contract)
                if a.v8_six_stop:
                    from w1196_v8.six_stop import configure as configure_six, verify as verify_standing
                    configure_six(cfg, stand_contract, long_cruise=a.v8_six_stop_long_cruise)
                    if a.v8_forward_cruise:
                        from w1196_v8.forward_cruise import configure as configure_forward, verify as verify_standing
                        configure_forward(cfg, stand_contract)
        if a.v8_76600_trial:
            from w1196_v8.balanced_cruise import configure as configure_trial
            stand_contract['sampling_trial'] = configure_trial(cfg, a.v8_76600_trial)
        agent.experiment_name='w1196_v8_flat_'+standing_variant_name
        agent.run_name=f'from_flat_{a.checkpoint.stem}_seed{a.seed}'
        save(standing_variant+'_contract.json',stand_contract)
    if a.speed_06:
        from speed_curriculum import configure
        speed_contract=configure(cfg)
        save('speed_contract.json',speed_contract)
    if a.v9_scratch:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from w1196_v9.configuration import configure
        v9_contract=configure(cfg)
        save('v9_contract.json',v9_contract)
        gym.register(id='Unitree-W1196-Velocity-V9-PACE-DC',
            entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',
            disable_env_checker=True)
    if a.v10_scratch:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from w1196_v10.configuration import configure
        v10_contract=configure(cfg,posture_revision=bool(a.v10_posture_source or a.v10_posture_repair))
        if a.v10_forward_transitions:
            from w1196_v10.transitions import configure as configure_transitions
            configure_transitions(cfg,v10_contract)
        if a.v10_posture_source:
            agent.algorithm.learning_rate=1e-4
            agent.algorithm.schedule='fixed'
        if a.v12_running:
            from w1196_v12.configuration import configure as configure_running
            configure_running(cfg, v10_contract, step_transfer=a.v12_step_transfer, fixed_period=a.v12_fixed_period)
            agent.experiment_name=f'w1196_{a.experiment_version}_running'
            agent.run_name=f'scratch_running_edge_clearance_seed{a.seed}'
            if a.v12_step_transfer and a.checkpoint:
                agent.run_name=f'step_transfer_from_{a.checkpoint.stem}_seed{a.seed}'
                v10_contract.update(initialization='checkpoint_resume', from_scratch=False)
            if a.v13_fixed_period:
                v10_contract.update(version='v13', variant='flat_running_step_transfer_fixed050')
                if a.v13_forward_recovery:
                    from w1196_v13.recovery import configure as configure_recovery
                    configure_recovery(cfg,v10_contract)
                if a.v13_forward_balance:
                    from w1196_v13.forward_balance import configure as configure_balance
                    configure_balance(cfg, v10_contract)
                if a.v13_midstance_sole:
                    from w1196_v13.sole_contact import configure as configure_sole
                    configure_sole(cfg, v10_contract)
                if a.v13_sole_load:
                    from w1196_v13.sole_load import configure as configure_load
                    configure_load(cfg, v10_contract)
                if a.v13_step_quality:
                    from w1196_v13 import foot_heading, step_sole_load, step_symmetry
                    from w1196_v13 import sole_penalty
                    load_module = sole_penalty if a.v13_sole_penalty else step_sole_load
                    for module in (foot_heading, load_module, step_symmetry):
                        module.configure(cfg, v10_contract)
                    v10_contract['variant'] = ('flat_running_fixed050_sole_penalty' if a.v13_sole_penalty else 'flat_running_fixed050_step_quality')
                origin = 'from_'+a.checkpoint.stem if a.checkpoint else 'scratch'
                agent.run_name=f'{v10_contract["variant"]}_{origin}_seed{a.seed}'
        save(a.experiment_version+'_contract.json',v10_contract)
        gym.register(id=f'Unitree-W1196-Velocity-{a.experiment_version.upper()}-PACE-DC',
            entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',
            disable_env_checker=True)
    yaw_friction_contract=None
    if a.yaw_cycle_repair or a.joint_friction_dr:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from w1196_yaw.configuration import configure as configure_yaw_friction
        yaw_friction_contract=configure_yaw_friction(cfg,a.yaw_cycle_repair,a.joint_friction_dr)
        if a.v12_running and a.yaw_cycle_repair:
            yaw_friction_contract['net_yaw_window_seconds'] = v10_contract['net_yaw_window_s']
        save('yaw_friction_contract.json',yaw_friction_contract)
        if a.v10_scratch:
            v10_contract.update(yaw_friction_revision=yaw_friction_contract,
                actuators_randomization_symmetry_observations_terminations_unchanged=not a.joint_friction_dr,
                nominal_actuator_parameters_unchanged=True)
            if a.yaw_cycle_repair:v10_contract['velocity_frame']='yaw-only horizontal, true projected-forward heading rate'
            save(a.experiment_version+'_contract.json',v10_contract)
        if a.v11_rough:
            v11_contract['yaw_friction_revision']=yaw_friction_contract
            v11_contract['unchanged']=[x for x in v11_contract['unchanged']
                if not (a.yaw_cycle_repair and x=='reward weights and finite-hit height formula')
                and not (a.joint_friction_dr and x=='randomization')]
            save('v11_contract.json',v11_contract)
    if a.checkpoint:
        agent.resume=True;agent.load_run=a.checkpoint.parent.name;agent.load_checkpoint=a.checkpoint.name
    task=f'Unitree-W1196-Velocity-{a.experiment_version.upper()}-PACE-DC'
    if a.v14_marching:
        task = 'Unitree-W1196-Marching-V14-PACE-DC'
    if a.v17:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v17.marching import configure as configure_v17
        v17_contract = configure_v17(cfg, millisecond=a.v17_millisecond, align_feet=a.v17_align_feet)
        if a.v17_heading_gain is not None:
            v17_contract['heading_control_stiffness'] = a.v17_heading_gain
        task = 'Unitree-W1196-Marching-V17-PACE-DC'
        agent.experiment_name = 'w1196_v17_marching'
        save('v17_contract.json', v17_contract)
    env=gym.make(task,cfg=cfg).unwrapped
    try:
        art=env.scene['robot'];names=art.joint_names
        assert len(art.actuators)==12
        assert all(type(act) is PaceDCMotor and not act.is_implicit_model for act in art.actuators.values())
        curve_checks={}
        for name,act in art.actuators.items():
            g=params['torque_speed_envelope']['groups']['small' if name.endswith('6') else 'large']
            assert abs(float(act._saturation_effort)-g['saturation_effort'])<1e-6
            torch.testing.assert_close(act.effort_limit,torch.full_like(act.effort_limit,g['effort_limit']))
            torch.testing.assert_close(act.velocity_limit,torch.full_like(act.velocity_limit,g['velocity_limit']))
            curve_checks[name]=dict(g)
        save('torque_speed_envelope_verified.json',dict(joints=curve_checks,official_pace_dc=True,
             pd_and_output_limits_unchanged=True,full_envelope_measured=False))
        for field,attribute in [('armature','default_joint_armature'),('viscous_friction','default_joint_viscous_friction_coeff'),
                                ('static_dynamic_friction','default_joint_friction_coeff')]:
            expected=torch.tensor([params['joints'][n.removeprefix('joint_')][field] for n in names],device=env.device)
            torch.testing.assert_close(getattr(art.data,attribute)[0],expected,atol=1e-7,rtol=1e-5)
        env.reset()
        if yaw_friction_contract:
            from w1196_yaw.validation import verify
            save('yaw_friction_runtime_verified.json',verify(env,yaw_friction_contract))
        torch.testing.assert_close(art.data.joint_pos_target,art.data.joint_pos,rtol=0,atol=1e-7)
        bias=env._joint_zero_bias.clone()
        bias_ids = [names.index(n) for n in calibration_contract['joints']]
        other_ids = [i for i in range(12) if i not in bias_ids]
        assert bias[:,bias_ids].abs().max() <= calibration_contract['range_rad'][1]
        if 'additional_joints' in calibration_contract:
            assert {names[i] for i in other_ids} == set(calibration_contract['additional_joints'])
            assert bias[:,other_ids].abs().max() <= calibration_contract['additional_range_rad'][1]
            bias_ids += other_ids
        else:
            assert torch.count_nonzero(bias[:,other_ids]) == 0
        if a.num_envs>=32:
            for j in bias_ids:assert bias[:,j].min()<0<bias[:,j].max()
            assert torch.unique(bias[:,bias_ids].T, dim=0).shape[0] == len(bias_ids)
        policy_joint=cfg.observations.policy.joint_pos_rel.func(env)
        physical_joint=art.data.joint_pos-art.data.default_joint_pos
        torch.testing.assert_close(policy_joint,physical_joint+bias,atol=1e-7,rtol=0)
        torch.testing.assert_close(cfg.observations.critic.joint_pos_rel.func(env),physical_joint)
        action_term=env.action_manager.get_term('JointPositionAction')
        extra=env.pace_extra_delay.clone()
        assert extra.min()>=cfg.pace_extra_delay_steps[0] and extra.max()<=cfg.pace_extra_delay_steps[1]
        if a.num_envs>=32:assert extra.unique().numel()>1
        expected_columns = 12 if a.randomization_profile == 'per_joint' else 2
        assert extra.shape == (a.num_envs, expected_columns)
        if a.num_envs >= 32:
            assert torch.unique(extra.T, dim=0).shape[0] == expected_columns
        delay_check={'contract':delay_randomization_contract(cfg),
                     'extra_histogram':torch.bincount(extra.flatten(),minlength=5).cpu().tolist(),
                     'extra_group_samples':env.pace_delay_sampler.extra[:32].cpu().tolist(),'joints':{}}
        fitted_steps = {name: round(params['joints'][name]['command_delay_seconds'] / env.physics_dt)
                        for name in art.actuators}
        for name,act in art.actuators.items():
            baseline=fitted_steps[name]
            joint_extra=env.pace_delay_sampler.for_joint(name)
            for buffer in act.delay_buffers.values():
                torch.testing.assert_close(buffer.time_lags,joint_extra+baseline,check_dtype=False)
                assert buffer.history_length>=baseline+cfg.pace_extra_delay_steps[1]
            delay_check['joints'][name]={'fitted_steps':baseline,
                'total_range_steps':[baseline+x for x in cfg.pace_extra_delay_steps],
                'observed_steps':sorted(act.delay_buffers['position'].time_lags.unique().cpu().tolist())}
        for act in art.actuators.values():act.reset(None)
        history=[]
        env_indices=torch.arange(a.num_envs,device=env.device)
        for step in range(max(16, max(fitted_steps.values()) + cfg.pace_extra_delay_steps[1] + 2)):
            action=torch.tensor([.008*step*(i+1)/12 for i in range(12)],device=env.device).expand(a.num_envs,-1)
            action_term.process_actions(action)
            encoder_target=action_term.processed_actions.clone()
            target=encoder_target-bias
            history.append(target.clone());q=art.data.joint_pos.clone();dq=art.data.joint_vel.clone()
            for _ in range(cfg.decimation):
                action_term.apply_actions()
                torch.testing.assert_close(art.data.joint_pos_target,target,atol=1e-7,rtol=0)
                torch.testing.assert_close(action_term.processed_actions,encoder_target)
            art.set_joint_velocity_target(torch.zeros_like(target));art.set_joint_effort_target(torch.zeros_like(target))
            env.scene.write_data_to_sim()
            for name,act in art.actuators.items():
                j=names.index('joint_'+name);lag=env.pace_delay_sampler.for_joint(name)+fitted_steps[name]
                for buffer in act.delay_buffers.values():
                    torch.testing.assert_close(buffer.time_lags,lag,check_dtype=False)
                delayed=torch.stack(history)[(step-lag).clamp_min(0),env_indices,j].unsqueeze(-1)
                expected=act.stiffness*(delayed-q[:,j:j+1])-act.damping*dq[:,j:j+1]
                torch.testing.assert_close(act.computed_effort,expected,atol=1e-4,rtol=1e-5)
                v=dq[:,j:j+1].clamp(-act._vel_at_effort_lim,act._vel_at_effort_lim)
                hi=torch.minimum(act.effort_limit,act._saturation_effort*(1-v/act.velocity_limit))
                lo=torch.maximum(-act.effort_limit,act._saturation_effort*(-1-v/act.velocity_limit))
                torch.testing.assert_close(act.applied_effort,torch.clamp(expected,lo,hi),atol=1e-4,rtol=1e-5)
                assert torch.count_nonzero(act.encoder_bias)==0
            env.sim.step(render=False);env.scene.update(env.physics_dt)
        env._reset_idx(torch.tensor([0],device=env.device))
        torch.testing.assert_close(art.data.joint_pos_target[0],art.data.joint_pos[0],rtol=0,atol=1e-7)
        torch.testing.assert_close(env.pace_extra_delay[1:],extra[1:])
        torch.testing.assert_close(env._joint_zero_bias[1:],bias[1:])
        for name,act in art.actuators.items():
            for buffer in act.delay_buffers.values():
                torch.testing.assert_close(buffer.time_lags,env.pace_delay_sampler.for_joint(name)+fitted_steps[name],check_dtype=False)
        env.reset()
        if a.num_envs>=32:assert torch.any(env.pace_extra_delay!=extra)
        if a.num_envs>=32:assert torch.any(env._joint_zero_bias[:,bias_ids]!=bias[:,bias_ids])
        delay_check.update(command_history_and_dc_envelope=True,constant_within_episode=True,
                           partial_reset_isolation=True,resampled_on_reset=True,reset_pose_seeded=True)
        save('delay_randomization_verified.json',delay_check)
        save('zero_bias_verified.json',dict(contract=calibration_contract,
            observed_ranges_rad={names[j]:[float(bias[:,j].min()),float(bias[:,j].max())] for j in bias_ids},
            only_L5_R5=other_joint_bias_deg is None,only_L6_R6=j6_only_bias,independent_joint_samples=True,actor_observation_plus_bias=True,
            physical_target_minus_bias=True,no_repeated_substep_subtraction=True,
            critic_unbiased=True,partial_reset_isolation=True,resampled_on_reset=True,
            combined_bias_command_delay_dc_verified=True,pace_internal_bias_zero=True))
        if a.v10_scratch:
            if a.v10_forward_transitions:
                from w1196_v10.transitions import verify
            else:
                from w1196_v10.runtime_checks import verify
            save(a.experiment_version+'_sampler_verified.json',verify(env))
            if a.v12_running:
                from w1196_v12.configuration import verify_running
                save(a.experiment_version+'_gait_verified.json', verify_running(env))
                if a.v13_forward_recovery:
                    from w1196_v13.recovery import verify_recovery
                    save('forward_recovery_verified.json', verify_recovery(env))
                if a.v13_forward_balance:
                    from w1196_v13.forward_balance import verify as verify_balance
                    save('forward_balance_verified.json', verify_balance(env))
                if a.v13_midstance_sole:
                    from w1196_v13.sole_contact import verify as verify_sole
                    save('midstance_sole_verified.json', verify_sole(env))
                if a.v13_sole_load:
                    from w1196_v13.sole_load import verify as verify_load
                    save('sole_load_verified.json', verify_load(env))
                if a.v13_step_quality:
                    save('step_quality_verified.json', {
                        module.__name__.split('.')[-1]: module.verify(env)
                        for module in (foot_heading, load_module, step_symmetry)
                    })
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        obs=wrapped.get_observations();assert obs['policy'].shape==(a.num_envs,705) and obs['critic'].shape==(a.num_envs,3735)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=str(a.output),device=a.device)
        if a.symmetry_mode=='off':assert runner.alg.symmetry is None
        else:
            assert runner.alg.symmetry['use_data_augmentation']
            assert runner.alg.symmetry['use_mirror_loss']
        symmetry_contract=dict(mode=a.symmetry_mode,data_augmentation=a.symmetry_mode=='full',
            mirror_loss=a.symmetry_mode=='full',mirror_loss_coeff=1. if a.symmetry_mode=='full' else 0.,
            environment_rewards_changed=a.v10_scratch or a.yaw_cycle_repair or bool(standing_variant) or v14)
        save('alignment_verified.json',dict(randomization_profile=a.randomization_profile,
            static_friction_range=list(cfg.events.physics_material.params['static_friction_range']),
            dynamic_friction_range=list(cfg.events.physics_material.params['dynamic_friction_range']),
            rewards_equal_v2=not (a.v10_scratch or a.yaw_cycle_repair or bool(standing_variant) or v14),other_ppo_options_equal_v2=not (a.humo_v4_package or a.v8_quiet_walk or v14),symmetry=symmetry_contract,
            independent_delay_groups=True, delay_group_count=expected_columns,
            runtime_symmetry_object_is_none=runner.alg.symmetry is None))
        assert not runner.alg.optimizer.state_dict()['state'] and runner.current_learning_iteration==0
        continuation=None
        if a.checkpoint:
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'w1196_v2'))
            from finetune_state import restore
            source=json.loads((a.checkpoint.parent/'provenance.json').read_text())
            allowed_sources = ('v12','v13') if a.v13_fixed_period else (('v12',) if a.v12_step_transfer else ('v8',))
            assert source['experiment_version'] in (('v17',) if a.v17_align_feet else ('v14',) if a.v14_resume else allowed_sources)
            assert source['parameters_sha256']==cfg.pace_parameters_sha256
            iteration=int(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['iter'])
            if a.v14_resume:
                sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
                from w1196_v14.resume import verify_source, verify_configs
                verify_source(a.checkpoint, source, admission, v14_contract, iteration, v17_parent=a.v17_align_feet,
                              requested_delay_profile=a.v14_delay_profile, requested_bias_deg=a.v14_joint_zero_bias_deg, requested_j6_only=a.v14_j6_only_zero_bias,
                              requested_reward_profile=a.v14_walking_reward_profile, requested_heading=a.v14_heading_command)
            continuation=restore(runner,a.checkpoint,iteration)
            if a.v8_quiet_walk:
                runner.alg.learning_rate = agent.algorithm.learning_rate
                for group in runner.alg.optimizer.param_groups:
                    group['lr'] = runner.alg.learning_rate
                assert runner.alg.schedule == 'fixed'
                continuation['finetune_fixed_lr'] = runner.alg.learning_rate
            continuation['first_continuation_iteration']=continuation.pop('first_finetune_iteration')
            assert a.until_stopped or a.max_iterations>runner.current_learning_iteration
            env.common_step_counter=runner.current_learning_iteration*agent.num_steps_per_env
            continuation.update(num_envs=a.num_envs,flat_only=a.flat_only,
                target_global_iterations=a.max_iterations,save_interval=agent.save_interval,
                environment_episodes_restarted=True,global_step_counter=env.common_step_counter,
                terrain_only_change=a.flat_only and not a.v12_step_transfer,
                rewards_commands_randomization_actuators_symmetry_unchanged=not a.v12_step_transfer)
            if a.v14_resume:
                if a.until_stopped:
                    continuation.update(target_global_iterations=None, until_stopped=True,
                                        milestone_interval=a.max_iterations-1)
                delay_changed = source['randomization_profile'] != a.randomization_profile
                previous_bias_deg = source['v14_contract'].get('other_joint_bias_deg')
                previous_j6_only = source['v14_contract'].get('j6_only_zero_bias', False)
                bias_changed = previous_bias_deg != other_joint_bias_deg or previous_j6_only != j6_only_bias
                reward_changed = source['v14_contract'].get('walking_reward_profile') != walking_reward_profile
                heading_changed = v14_contract.get("heading_command", False) != source['v14_contract'].get("heading_command", False)
                continuation.update(terrain_only_change=False, source_num_envs=source['num_envs'],
                    source_delay_profile=source['randomization_profile'], target_delay_profile=a.randomization_profile,
                    rewards_commands_randomization_actuators_symmetry_unchanged=not (delay_changed or bias_changed or reward_changed or heading_changed),
                    optimizer_state_entries=len(runner.alg.optimizer.state_dict()['state']),
                    ppo_schedule=runner.alg.schedule, rng_and_simulator_state_restored=False)
                if other_joint_bias_deg is not None:
                    continuation.update(source_other_joint_bias_deg=previous_bias_deg,
                                        target_other_joint_bias_deg=other_joint_bias_deg,
                                        source_j6_only_zero_bias=previous_j6_only, target_j6_only_zero_bias=j6_only_bias)
            save('continuation_provenance.json',continuation)
        provenance=dict(task=task,experiment_version=a.experiment_version,initialization='random',loaded_checkpoint=None,
            optimizer_state_entries_at_start=0,initial_iteration=0,seed=a.seed,num_envs=a.num_envs,target_iterations=a.max_iterations,
            parameters_sha256=cfg.pace_parameters_sha256,
            v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=not a.v10_scratch,
            other_events_actions_observations_unchanged_except_paired_encoder_bias=a.randomization_profile=='v6',
            v2_v4_ppo_unchanged=a.symmetry_mode=='full' and not (a.humo_v4_package or a.v8_quiet_walk or v14),encoder_zero_bias=True,pace_internal_encoder_bias=False,
            randomization_profile=a.randomization_profile,symmetry=symmetry_contract,
            pd_and_numeric_effort_velocity_limits_unchanged=True,
            actuator_class=PaceDCMotor.__module__+'.'+PaceDCMotor.__name__,is_implicit_model=False,
            official_actuator_sha256=hashlib.sha256(Path(inspect.getfile(PaceDCMotor)).read_bytes()).hexdigest(),
            changed=['new all-12 PACE fits with R1 supplemental evidence','dyno-constrained constant-torque segment with unmeasured high-speed extrapolation','restore PPO symmetry augmentation and mirror loss'],
            command_delay_randomization=delay_randomization_contract(cfg),
            encoder_zero_bias_randomization=calibration_contract,
            reference_experiment='V7',parameter_validation_chain=admission,
            command_delay_and_dc_envelope_verified=True,reset_pose_seeding_verified=True,diagnostic_only=a.diagnostic)
        if v14:
            bound_exploration(runner.alg, agent.exploration_std_bounds)
            provenance.update(reference_experiment='V8 flat walking', experiment_variant='flat_scratch_paired_pace',
                v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=False,
                changed=['shared bilateral PACE fit', 'standing draw and gated phase',
                         'quiet standing and bounded disturbance recovery objectives',
                         'half-cycle joint symmetry during alternating straight walking',
                         'sustained force and displaced anchor on both standing and walking',
                         'episode-specific joint friction', 'bounded per-joint PPO exploration'], v14_contract=v14_contract)
        if a.v14_marching:
            provenance.update(experiment_variant='flat_marching_paired_pace', changed=v14_contract['changes'])
        if v14 and a.randomization_profile == 'per_joint':
            provenance['changed'] = [*provenance['changed'], 'independent per-joint command delay sampling']
        if other_joint_bias_deg is not None:
            bias_description = ('episode encoder zero bias only on L6/R6' if j6_only_bias
                                else 'episode encoder zero bias on ten non-J5 joints')
            provenance['changed'] = [*provenance['changed'], bias_description]
        if continuation:
            provenance.update(initialization='checkpoint_resume',loaded_checkpoint=str(a.checkpoint.resolve()),
                optimizer_state_entries_at_start=len(runner.alg.optimizer.state_dict()['state']),
                initial_iteration=runner.current_learning_iteration,reference_experiment='V8 20000',
                changed=['terrain: original flat tiles only','local parallel environments: '+str(a.num_envs)],
                continuation=continuation)
            if a.v14_resume:
                if a.until_stopped:
                    provenance.update(target_iterations=None, until_stopped=True, milestone_interval=a.max_iterations-1)
                provenance.update(experiment_variant='flat_paired_pace_resume',
                    reference_experiment=f'V14 paired walking {iteration}',
                    changed=['independent per-joint command delay sampling'] if delay_changed else [],
                    source_checkpoint_sha256=continuation['source_checkpoint_sha256'])
                if heading_changed:
                    provenance['changed'].append('heading targets converted to yaw rate in the training command generator')
                if bias_changed:
                    provenance['changed'].append(bias_description)
                if reward_changed:
                    parent_profile = source['v14_contract'].get('walking_reward_profile')
                    if not parent_profile:
                        provenance['changed'].extend(['direction-specific horizontal velocity tracking widths',
                                                      'swing clearance reward weight 1.0 to 1.15'])
                    if walking_reward_profile == LATERAL_RAMP_PROFILE:
                        provenance['changed'].append('projected sole clearance: cost starts at 3 cm, rises to 1 at 2 cm, then steepens')
                        if tuple(source['v14_contract']['command_ranges']['vy']) != (-.25, .25):
                            provenance['changed'].append('lateral sampling and deployment range +/-0.25 m/s')
                    elif walking_reward_profile == LATERAL_GAP3_PROFILE:
                        provenance['changed'].extend(['lateral sampling and deployment range +/-0.25 m/s',
                            'projected sole clearance: 4 cm outer margin and stronger 2.5 cm inner margin'])
                    elif walking_reward_profile == LATERAL_GAP4_PROFILE:
                        provenance['changed'].extend(['lateral sampling and deployment range +/-0.15 m/s',
                            'mixed lateral commands: projected sole clearance cost below 4 cm, stronger below 2 cm'])
                    elif walking_reward_profile == LATERAL_PROFILE:
                        provenance['changed'].append('lateral-dominant commands: projected sole clearance below 2 cm')
        if standing_variant:
            continuation.update(terrain_only_change=False,
                rewards_commands_randomization_actuators_symmetry_unchanged=False,
                source_checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
            save('continuation_provenance.json',continuation)
            if a.v8_76600_trial:
                from w1196_v8.ab_verify_configs import SOURCE_HASHES, verify_trial_source
                verify_trial_source(a.checkpoint, iteration, a.v8_76600_trial, continuation['source_checkpoint_sha256'])
                if iteration != 76600 and source['stand_pose'] != stand_contract:
                    raise ValueError('Resolved standing and sampling settings differ from the selected arm')
            elif a.v8_stand_push:
                assert iteration == 76600 and continuation['source_checkpoint_sha256']=='32be3fe803e03b3fcc122df5eaeafd57870c345afd84c61d5fd9fa7a71027588'
            elif a.v8_stand_pose:
                assert iteration == 75000 and continuation['source_checkpoint_sha256']=='aa11970fd9021cfa61475ddcbb52eb48b1bc55ec6103e7c68dcae6fb9ca16325'
            provenance.update(reference_experiment=f'V8 flat {iteration}',experiment_variant='flat_'+standing_variant,
                v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=False,
                changed=['gate gait phase and both phase rewards on command magnitude',
                         ('standing-only physical joint deviation from nominal' if a.v8_stand_pose
                          else 'add two-cycle net heading error with commanded yaw subtracted')],
                **{standing_variant:stand_contract})
            if a.v8_76600_trial:
                changed = (['10% of native moving draws replaced with uniformly sampled single-axis commands']
                           if a.v8_76600_trial == 'balanced' else [])
                provenance.update(experiment_variant='flat_'+standing_variant_name, changed=changed,
                                  reference_experiment='Historical V8 flat stand-pose 76600')
                continuation.update(rewards_commands_randomization_actuators_symmetry_unchanged=iteration != 76600 or not changed,
                                    rewards_randomization_actuators_symmetry_unchanged=True,
                                    reference_76600_sha256=SOURCE_HASHES['model_76600.pt'],
                                    reference_76600_sampling_trial=a.v8_76600_trial)
                save('continuation_provenance.json',continuation)
            if a.v8_quiet_walk:
                provenance['changed'] = ['20% sampled zero commands', '0.4 s stop blend for phase and standing objectives', 'exact nominal pose and quiet loaded double support during stops', 'fixed PPO learning rate 1.5e-5']
            if a.v8_straight_stop:
                provenance['changed'] += ['straight-only net heading cost over two cycles', ('six-direction starts/stops and directional braking cost' if a.v8_six_stop else 'sample short and long forward/reverse starts and stops'), 'transition balance cost and delayed standing posture after command release']
            if a.v8_six_stop_long_cruise:
                provenance['changed'] += ['use 3.0–4.5 s for all first scripted moves before braking']
            if a.v8_forward_cruise:
                provenance['changed'] += ['dedicated 10–15 s forward command at episode start',
                    'one gait-cycle mean forward underspeed cost after 1.2 s at constant pure forward command']
            if a.v8_recovery_step:
                provenance['changed'] = ['standing push exposure with clean controls', 'balance-dependent standing pose and foot spacing costs']
                if a.v8_pull_recovery:
                    provenance['changed'] = ['native 76600 command distribution and standing fraction',
                        ('interval velocity kicks at all commands and sustained pulls during zero commands'
                         if a.v8_standing_velocity_kick else
                         'original velocity kicks while walking, sustained pulls only during zero commands'),
                        'directional loaded recovery step and post-release nominal stance']
                    if a.v8_strict_standing_pose:
                        provenance['changed'].append('quiet zero-command joint pose deadband removed')
                    if a.v8_pull_velocity_std:
                        width_y = a.v8_pull_lateral_std or a.v8_pull_velocity_std
                        provenance['changed'].append(f'planar velocity tracking weight {a.v8_pull_velocity_weight:g}, x/y widths {a.v8_pull_velocity_std:g}/{width_y:g} m/s')
            elif a.v8_stand_push:
                provenance['changed'] = ['standing-only finite horizontal pushes', 'soften default pose cost during externally scheduled recovery']
        if a.speed_06:
            continuation.update(terrain_only_change=False,
                rewards_commands_randomization_actuators_symmetry_unchanged=False,
                rewards_randomization_actuators_symmetry_unchanged=True)
            save('continuation_provenance.json',continuation)
            provenance.update(experiment_variant='flat_speed06',
                reference_experiment='V8 flat '+str(iteration),
                v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=False,
                rewards_terminations_gait_unchanged=True,
                changed=['forward speed curriculum 0.50 -> 0.55 -> 0.60',
                         'direction-balanced command sampling with 30 percent forward',
                         'command acceleration limits 0.5/0.5/1.5'],speed_contract=speed_contract,
                diagnostic_only=a.speed_smoke)
        if a.v11_rough:
            v11_contract.update(source_checkpoint='V8 flat '+a.checkpoint.name,
                source_checkpoint_path=str(a.checkpoint.resolve()),source_iteration=iteration,
                source_checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
            save('v11_contract.json',v11_contract)
            continuation.update(terrain_only_change=False,terrain_curriculum_changed=True,
                finite_height_scan_handling=True,reward_weights_commands_randomization_actuators_symmetry_unchanged=a.v11_forward_max==.5,
                reward_weights_randomization_actuators_symmetry_unchanged=True,
                rewards_commands_randomization_actuators_symmetry_unchanged=False)
            save('continuation_provenance.json',continuation)
            provenance.update(reference_experiment=f'V8 flat {iteration}',experiment_variant='standard_rough_scaled',
                v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=False,
                reward_weights_commands_gait_unchanged=a.v11_forward_max==.5,reward_weights_gait_unchanged=True,terminations_unchanged=False,terrain_curriculum_changed=True,
                finite_height_scan_handling=True,
                changed=['scaled IsaacLab ROUGH_TERRAINS_CFG and its terrain progression',
                         'restart terrain levels at 0; actor critic optimizer and adaptive LR restored',
                         'finite-hit height mean; terminate all-no-hit scan episodes',
                         'forward command and curriculum limit '+str(a.v11_forward_max)+' m/s'],
                v11_contract=v11_contract)
        if a.v9_scratch:
            provenance.update(experiment_variant='flat_speed06_gait05_scratch',
                reference_experiment='V8 actuator/randomization/rewards',
                v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=False,
                rewards_terminations_unchanged=True, v9_contract=v9_contract,
                changed=['flat terrain only','random actor critic and fresh optimizer',
                         'fixed gait period 0.5 seconds','forward command max 0.6 from first iteration',
                         'direction-balanced commands and 0.5/0.5/1.5 command slew'])
            assert runner.current_learning_iteration==0 and not runner.alg.optimizer.state_dict()['state']
            if a.v10_posture_repair and not a.v10_posture_source:
                provenance['changed'] += ['phase-dependent knee flexion soft band',
                    'full-cycle sagittal joint mean symmetry','bounded pitch/roll soft band']
                provenance['experiment_variant']='running_posture_yaw_friction_scratch' if yaw_friction_contract else 'running_posture_scratch'
        if a.v10_scratch and not continuation:
            provenance.update(experiment_variant='flat_speed06_running_scratch',
                reference_experiment='V9 fixed gait and V8 frozen actuators/randomization/symmetry',
                rewards_terminations_unchanged=False, terminations_unchanged=True, v10_contract=v10_contract,
                changed=['flat terrain only','random actor critic and fresh optimizer',
                         'fixed 0.5 second gait, high-speed stance duty 0.40 and 20 percent flight',
                         'balanced low/middle/high forward speeds up to 0.6',
                         'periodic force and foot velocity composition; relax pitch/vertical motion and remove fore-aft foot separation cost',
                         'foot heading and crossing costs; phase clearance target; initial policy std 0.3'])
            assert runner.current_learning_iteration==0 and not runner.alg.optimizer.state_dict()['state']
        if a.humo_v4_package:
            from humoslope_v4.adaptation import install
            transfer=install(runner,a.humo_v4_package,a.output,obs,a.humo_v4_warmup)
            provenance.update(experiment_variant='colleague91600_pace_finetune',
                initialization='verified_exported_actor_warm_start',loaded_checkpoint=None,
                reference_experiment='colleague 91600',actor_transfer=transfer,
                changed=['12 PACE actuators and fitted nominal dynamics/delay',
                         'fresh critic and optimizer; actor frozen for initial critic warmup',
                         'fixed small actor learning rate and explicit initial exploration std'],
                rewards_commands_curriculum_terrain_equal_colleague=True)
        if a.v10_posture_source:
            source=json.loads((a.v10_posture_source.parent/'provenance.json').read_text())
            assert source['experiment_version']=='v10' and source['parameters_sha256']==cfg.pace_parameters_sha256
            payload=torch.load(a.v10_posture_source,map_location='cpu',weights_only=False)
            assert all(torch.isfinite(v).all() for v in payload['model_state_dict'].values())
            runner.alg.policy.load_state_dict(payload['model_state_dict'],strict=True)
            with torch.no_grad():
                if hasattr(runner.alg.policy,'std'):runner.alg.policy.std.fill_(.15)
                else:runner.alg.policy.log_std.fill_(float(torch.log(torch.tensor(.15))))
            runner.current_learning_iteration=int(payload['iter'])+1
            assert a.max_iterations>runner.current_learning_iteration
            assert not runner.alg.optimizer.state_dict()['state']
            env.common_step_counter=runner.current_learning_iteration*agent.num_steps_per_env
            v10_contract.update(initialization='V10 actor and critic warm start; fresh optimizer',from_scratch=False)
            save('v10_contract.json',v10_contract)
            provenance.update(initialization='v10_posture_warm_start',loaded_checkpoint=str(a.v10_posture_source),
                source_checkpoint_sha256=hashlib.sha256(a.v10_posture_source.read_bytes()).hexdigest(),
                initial_iteration=runner.current_learning_iteration,experiment_variant='running_posture_repair',
                changed=['phase-dependent knee flexion soft band','full-cycle sagittal joint mean symmetry',
                         'bounded pitch/roll soft band','fresh optimizer at fixed 1e-4; exploration std 0.15'],
                previous_running_rewards_otherwise_unchanged=True,
                checkpoint_continuation='actor and critic weights restored; optimizer reset for changed rewards')
            save('posture_warm_start_verified.json',dict(source=str(a.v10_posture_source),
                sha256=provenance['source_checkpoint_sha256'],source_iteration=int(payload['iter']),
                first_iteration=runner.current_learning_iteration,optimizer_entries=0,learning_rate=1e-4,
                exploration_std=.15,strict_model_load=True,actuators_unchanged=not a.joint_friction_dr,
                nominal_actuator_parameters_unchanged=True,joint_friction_randomization=a.joint_friction_dr))
        if a.v10_forward_transitions:
            provenance['experiment_variant']='running_forward_transitions_scratch'
            provenance['changed']=[v for v in provenance['changed'] if 'balanced low/middle/high' not in v]
            provenance['changed'].extend(['scripted within-episode starts, cruise, braking and recovery',
                'straight foot alignment and acceleration-dependent continuous pitch', 'four physics samples per policy step for feet'])
        if yaw_friction_contract:
            provenance.update(yaw_friction_contract=yaw_friction_contract,
                previous_running_rewards_otherwise_unchanged=not a.yaw_cycle_repair,
                v2_v4_rewards_commands_curriculum_terminations_gait_unchanged=False)
            if a.yaw_cycle_repair:
                provenance.update(reward_weights_commands_gait_unchanged=False,reward_weights_gait_unchanged=False)
            provenance.setdefault('changed',[]).append('opt-in yaw/friction revision; see yaw_friction_contract.json')
            if a.v11_rough:
                continuation.update(reward_weights_commands_randomization_actuators_symmetry_unchanged=False,
                    reward_weights_randomization_actuators_symmetry_unchanged=False,
                    rewards_commands_randomization_actuators_symmetry_unchanged=False,
                    yaw_friction_contract=yaw_friction_contract)
                save('continuation_provenance.json',continuation)
        if a.v12_running:
            provenance.pop('v10_contract',None)
            provenance.update(experiment_variant='flat_running_sole_clearance_scratch',
                              reference_experiment='V10 forward transitions',
                              changed=['signed and near-height sole margin in all commands', 'command-dependent gait clock' if not a.v12_fixed_period else 'fixed 0.50 s gait clock',
                                       'fast-swing lowest collision point clearance', 'steady fast forward pitch allowance, 0 to +6 deg'])
            provenance[a.experiment_version+'_contract'] = v10_contract
            if a.v12_step_transfer:
                provenance.update(experiment_variant='flat_running_step_transfer',
                    reference_experiment=f'{source["experiment_version"].upper()} {iteration}' if continuation else 'V12 scratch',
                    changed=['per-foot lowest sole clearance and continuous swing unloading',
                             'forward single-support load transfer normalized to randomized body weight'],
                    terminations_unchanged=True)
                if a.v12_fixed_period:
                    provenance['changed'].append('fixed 0.50 s gait clock for all forward speeds')
                if a.v13_fixed_period:
                    provenance['experiment_variant'] = v10_contract['variant']
                if a.v13_forward_recovery:
                    provenance['changed'].extend(['six-step forward pitch perturbation during fast cruise',
                        'cost during forward lean, assessed at alternating loaded footfalls'])
                    if not continuation:
                        provenance['reference_experiment'] = 'V13 fixed 0.50 s 9000 comparison'
                if a.v13_forward_balance:
                    provenance['changed'].extend(['sustained straight foot-angle cost', 'lean-dependent leading sole and loaded landing placement costs'])
                    if continuation:
                        continuation['forward_balance'] = v10_contract['forward_balance']
                        save('continuation_provenance.json', continuation)
                if a.v13_midstance_sole:
                    provenance['changed'].append('lateral sole edge height during loaded midstance in straight forward motion')
                    if continuation:
                        continuation['midstance_sole_edge'] = v10_contract['midstance_sole_edge']
                        save('continuation_provenance.json', continuation)
                if a.v13_sole_load:
                    provenance['changed_from_parent'] = ['midstance_sole_load']
                    provenance['changed'].append('direct ground contact force over foot halves in loaded forward midstance')
                    if continuation:
                        continuation['midstance_sole_load'] = v10_contract['midstance_sole_load']
                        save('continuation_provenance.json', continuation)
                if a.v13_step_quality:
                    terms = ['landing_toe_in', 'midstance_sole_load', 'half_cycle_step_symmetry']
                    provenance['changed_from_parent'] = terms
                    provenance['changed'].extend(['per-foot inward heading at landing',
                        'per-step coverage of lateral and longitudinal sole regions',
                        'alternating left/right trajectories at a half-cycle offset'])
                    if continuation:
                        continuation['step_quality'] = {term: v10_contract[term] for term in terms}
                        save('continuation_provenance.json', continuation)
        if a.v17:
            continuation['rewards_commands_randomization_actuators_symmetry_unchanged'] = False
            save('continuation_provenance.json', continuation)
            provenance.update(experiment_variant='paired_straight_sole', v17_contract=v17_contract)
            provenance['changed'] += ['sole minimum clearance', 'straight segments with cycle heading cost', 'paired delay exposures']
        if a.v17_align_feet:
            provenance.update(experiment_variant='straight_foot_alignment', changed_from_parent=[
                'straight foot alignment during forward and reverse', '10 percent dedicated reverse draws with cycle heading cost'])
        if a.v17_heading_gain is not None:
            provenance['changed_from_parent'] = ['commands.base_velocity.heading_control_stiffness']
            continuation['heading_control_stiffness'] = a.v17_heading_gain
            save('continuation_provenance.json', continuation)
        save('provenance.json',provenance);shutil.copy2(a.parameters,a.output/'pace_parameters.json')
        shutil.copy2(a.validation,a.output/'pace_replay_validation.json')
        shutil.copy2(a.selection,a.output/'pace_selection.json')
        save('parameter_validation_chain.json',admission)
        dump_yaml(str(a.output/'params/env.yaml'),cfg);dump_yaml(str(a.output/'params/agent.yaml'),agent)
        if a.v14_resume:
            save('v14_migration_config_verified.json', verify_configs(a.checkpoint.parent,a.output,a.num_envs,v17=a.v17, millisecond=a.v17_millisecond, align_feet=a.v17_align_feet, heading_gain=a.v17_heading_gain,
                requested_delay_profile=a.v14_delay_profile, requested_bias_deg=a.v14_joint_zero_bias_deg, requested_j6_only=a.v14_j6_only_zero_bias,
                requested_reward_profile=a.v14_walking_reward_profile, requested_heading=a.v14_heading_command))
        export_deploy_cfg(env,str(a.output),policy_action_clip=agent.clip_actions)
        path=a.output/'params/deploy.yaml';export=yaml.safe_load(path.read_text())
        if a.v17_millisecond:
            # Export at the fitted/deployed 200 Hz cadence used by the common MuJoCo benchmark.
            assert export['physics_dt'] == .001 and export['step_dt'] == .02
            export['physics_dt'] = params['dt']
        if v14:
            from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.verify import verify
            if a.v14_marching:
                from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.marching import verify
            save('v14_runtime_verified.json', verify(env, export, v14_contract, v17=True, heading_gain=a.v17_heading_gain or .5) if a.v17 else verify(env, export, v14_contract))
            export['v14_contract'] = v14_contract
            if a.v17:
                from unitree_rl_lab.tasks.locomotion.robots.w1196_v17.marching import verify_pairs
                save('v17_runtime_verified.json', verify_pairs(env))
                export['v17_contract'] = v17_contract
        if standing_variant:
            save(standing_variant+'_runtime_verified.json',verify_standing(env,export,stand_contract))
            if a.v8_76600_trial:
                from w1196_v8.balanced_cruise import verify_sampling
                save('sampling_trial_verified.json', verify_sampling(env, a.v8_76600_trial))
        for name,group in export['actuators'].items():
            group['torque_model']='dc_motor'
            # The shared V2 exporter rounds display values to three significant
            # digits. Preserve the actual V8 curve and fitted dynamics instead.
            group['saturation_effort']=float(art.actuators[name]._saturation_effort)
            lag=params['joints'][name]['command_delay_steps'];group['delay']=[lag+round(x*cfg.sim.dt/export['physics_dt']) for x in cfg.pace_extra_delay_steps]
        for key,attribute in [('armature','default_joint_armature'),
                              ('friction','default_joint_friction_coeff'),
                              ('dynamic_friction','default_joint_dynamic_friction_coeff'),
                              ('viscous_friction','default_joint_viscous_friction_coeff')]:
            values=getattr(art.data,attribute)[0]
            export[key]=[float(values[names.index(n)]) for n in export['joint_names']]
        export['command_delay_steps']={n:params['joints'][n.removeprefix('joint_')]['command_delay_steps'] for n in export['joint_names']}
        export['pace_parameters_sha256']=cfg.pace_parameters_sha256;export['pace_model']='official_pace_dc_v0.2.0'
        export['command_delay_randomization']=delay_randomization_contract(cfg)
        export['encoder_zero_bias_randomization']=calibration_contract
        export['encoder_zero_bias']=False  # No additional fixed compensation on hardware.
        export['sim2sim_delay_default']='fitted_nominal_without_extra'
        export['sim2sim_zero_bias_default']='zero'
        if yaw_friction_contract:
            export['yaw_friction_training']=yaw_friction_contract
        export['torque_speed_envelope']=params['torque_speed_envelope']
        for n,g in export['actuators'].items():
            wanted=params['torque_speed_envelope']['groups']['small' if n.endswith('6') else 'large']['saturation_effort']
            assert abs(g['saturation_effort']-wanted)<1e-6
        export['delay_mode']='command'
        if a.speed_06:
            export['speed_curriculum']=speed_contract
            export['deployment_requires_command_slew_alignment']=True
            export['checkpoint_stage_required_before_selecting_command_max']=True
        if a.v9_scratch or a.v10_scratch:
            scratch_contract=v10_contract if a.v10_scratch else v9_contract
            export[a.experiment_version+'_contract']=scratch_contract
            export['command_slew_limits']=scratch_contract['command_slew_limits']
            assert export['gait_period']==.5
            assert export['commands']['base_velocity']['ranges']['lin_vel_x']==[-.3,.6]
            command=env.command_manager.get_term('base_velocity')
            if a.v12_running:
                command.metrics_prefix = a.experiment_version
            command.activate(a.output)
            assert command.stage==2 and command.cycle_mean.steps==25
            assert agent.save_interval==100
            from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.gait import get_phase
            if a.v12_running:
                export['gait_clock'] = v10_contract['gait_clock']
            expected_phase=command.gait_phase() if a.v12_running else (env.episode_length_buf*env.step_dt/.5)%1
            torch.testing.assert_close(get_phase(env).squeeze(1),expected_phase)
            save(a.experiment_version+'_runtime_verified.json',dict(contract=scratch_contract,
                initial_iteration=runner.current_learning_iteration,
                optimizer_state_entries=len(runner.alg.optimizer.state_dict()['state']),
                gait_phase_matches_export=True, save_interval=agent.save_interval,
                command_target_max=float(command.target[:,0].max()),
                nominal_actuator_parameters_sha256=cfg.pace_parameters_sha256))
        if a.humo_v4_package:
            export['humo_v4_contract']=dict(source_iteration=91600,source_actor_sha256=transfer['exported_actor_sha256'],
                colleague_reward_structure=True,pace_parameters_sha256=cfg.pace_parameters_sha256)
        if a.v11_rough:
            export['v11_contract']=v11_contract
        path.write_text(yaml.safe_dump(export,sort_keys=False))
        if a.humo_v4_package:
            from humoslope_v4.adaptation import audit_configuration
            save('colleague_configuration_verified.json',audit_configuration(a.output,a.humo_v4_package))
            # RSL initializes logger_type inside learn(); this snapshot precedes it.
            torch.save(dict(model_state_dict=runner.alg.policy.state_dict(),
                optimizer_state_dict=runner.alg.optimizer.state_dict(),iter=0,
                infos={'actor_transfer':transfer,'before_any_ppo_update':True}),a.output/'actor_initial.pt')
        if a.speed_06:
            command=env.command_manager.get_term('base_velocity')
            command.activate(a.output)
            # Save the curriculum level alongside every checkpoint. On continuation
            # restore the level but gather fresh disjoint statistics after episode reset.
            source_payload=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
            state=(source_payload.get('infos') or {}).get('speed_curriculum')
            if state:
                command.stage=int(state['stage'])
                command.cfg.ranges.lin_vel_x=(-.3, (.5,.55,.6)[command.stage])
                command.stage_start_step=state['stage_start_step']
                command.start_step=state['start_step']
                # The initial environment reset happened at stage zero. Seed fresh
                # episodes with the restored stage rather than a stale 0.5 target.
                command.active=False
                env.reset()
                command.active=True
                assert torch.all(command.episode_stage==command.stage)
                save('speed_resume_verified.json',dict(restored=state,
                    episodes_restarted_at_restored_stage=True,statistics_window_restarted=True))
            original_save=runner.save
            def save_speed_checkpoint(path,infos=None):
                original_save(path,infos={**(infos or {}),'speed_curriculum':command.state()})
            runner.save=save_speed_checkpoint
            if a.speed_smoke:
                infer=runner.get_inference_policy(device=env.device)
                observed_modes=set();max_step=torch.zeros(3,device=env.device)
                with torch.inference_mode():
                    obs=wrapped.get_observations()
                    for _ in range(1500):
                        prev=command.command.clone()
                        obs,rew,done,info=wrapped.step(infer(obs))
                        assert torch.isfinite(obs['policy']).all() and torch.isfinite(rew).all()
                        live=~done.bool()
                        if live.any():max_step=torch.maximum(max_step,(command.command[live]-prev[live]).abs().amax(0))
                        observed_modes.update(command.mode.tolist())
                        assert command.command[:,0].max() <= .50001
                    assert observed_modes==set(range(8))
                    assert torch.all(max_step <= command.increment+1e-6)
                save('speed_smoke_verified.json',dict(steps=1500,finite=True,
                    modes_seen=sorted(observed_modes),max_command_step=max_step.tolist(),
                    restored_model_and_optimizer=continuation,failures_by_mode=command.failures.tolist(),
                    episodes_by_mode=command.episodes.tolist(),no_ppo_updates=True))
                print('[SPEED SMOKE PASSED]',flush=True)
                return
        save('runtime.json',dict(pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]))
        print(f'[VERIFIED {a.experiment_version.upper()} PACE {provenance["initialization"]}] '+json.dumps(provenance),flush=True)
        if a.v8_forward_cruise:
            from w1196_v8.forward_cruise import initialize_episode_ages
            initialize_episode_ages(env)
        if a.until_stopped:
            from w1196_v14.resume import learn_until_stopped
            learn_until_stopped(runner, a.max_iterations-1)
        else:
            runner.learn(num_learning_iterations=a.max_iterations-runner.current_learning_iteration,init_at_random_ep_len=not a.v8_forward_cruise and not a.v10_forward_transitions)
        assert all(torch.isfinite(t).all() for t in runner.alg.policy.state_dict().values())
        save('completed.json',dict(iteration=runner.current_learning_iteration,finite_model=True))
        if runner.writer:runner.writer.flush();runner.writer.close()
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        if a.output.exists():save('failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
