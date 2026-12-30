"""All-joint V8 acquisition plan, reusing the reviewed button-driven state machine."""
from dataclasses import dataclass, asdict
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from protocol import ROOT, NAMES, DT, Chirp, support_pose
from highspeed import Controller as PreviousController, joint_limits, to_json
from rl_real_py.deployment_config import load_settings, check_multi_pd

PROFILE = 'w1196_coverage_v8_v1'
PLAN_PATH = ROOT / 'tools/w1196_pace/plans/w1196_coverage_v8.json'
READINESS = ROOT / 'reports/w1196_pace_v8_preparation/readiness.json'
PARAMETERS = ROOT / 'reports/w1196_pace_retest_20261106/official_retest_fit/pace_parameters.json'
RUNTIME_GUARD_REVISION = 'all_joint_velocity_caps_20261107'
# Runtime feedback allowance is shared by all 12 joints and the paired profile.
# Keep ENVELOPES and the frozen target plan unchanged for raw-data provenance.
RUNTIME_VELOCITY_CAPS = {1:5.5, 2:3.0, 3:5.5, 4:6.0, 5:5.5, 6:7.5}
SETTLING_GUARD_REVISION = 'measured_hold_velocity_20261109'
SETTLING_VELOCITY_TOLERANCE = .15
# Target coverage is a design objective, never a claim of measured acceptance.
ENVELOPES = {
    1: dict(q=[-.65,.30], speed=3.5, clearance=[-.90,.55], feedback_speed=4.5, error=.45),
    2: dict(q=[-.20,.20], speed=2.0, clearance=[-.24,.24], feedback_speed=3.0, error=.25),
    3: dict(q=[-.40,.48], speed=3.5, clearance=[-.65,.73], feedback_speed=4.5, error=.35),
    4: dict(q=[.10,1.40], speed=5.7, clearance=[.02,1.62], feedback_speed=6.0, error=.38),
    5: dict(q=[-.72,-.04], speed=3.5, clearance=[-.79,.10], feedback_speed=4.5, error=.30),
    6: dict(q=[-.28,.28], speed=6.0, clearance=[-.34,.34], feedback_speed=7.5, error=.20),
}


@dataclass(frozen=True)
class Wave(Chirp):
    phase: float = 0.
    harmonics: tuple = (1.,)

    def __post_init__(self):
        if self.joint not in NAMES:
            raise ValueError('Unknown joint')
        e = ENVELOPES[int(self.joint[1:])]
        scalars = [v for k,v in asdict(self).items() if k not in ('joint','harmonics')]
        if not np.isfinite(scalars).all() or not np.isfinite(self.harmonics).all():
            raise ValueError('Nonfinite waveform')
        if len(self.harmonics) not in (1,3) or self.harmonics[0]!=1. or any(v<=0 for v in self.harmonics):
            raise ValueError('Unsupported harmonic coefficients')
        if not (0 < self.amplitude <= (e['q'][1]-e['q'][0])/2+1e-9 and
                0 < self.f0 <= self.f1 <= 4. and self.f1*len(self.harmonics)<=5. and
                4<=self.duration<=60 and 1<=self.before<=10 and 1<=self.after<=10 and
                1<=self.taper<=self.duration/2):
            raise ValueError('Waveform exceeds campaign contract')
        if self.peak_speed()>e['speed']+.015:
            raise ValueError('Target speed exceeds campaign contract')

    def offset(self,t):
        u=np.clip(np.asarray(t)-self.before,0.,self.duration)
        envelope=np.sin(np.minimum(u/self.taper,1.)*np.pi/2)**2
        envelope*=np.sin(np.minimum((self.duration-u)/self.taper,1.)*np.pi/2)**2
        phase=self.phase+2*np.pi*(self.f0*u+.5*(self.f1-self.f0)*u*u/self.duration)
        signal=sum(w*np.sin((i+1)*phase) for i,w in enumerate(self.harmonics))/sum(self.harmonics)
        return self.amplitude*envelope*signal


def rows_for(joint):
    e=ENVELOPES[int(joint[1:])];lo,hi=e['q'];center=(lo+hi)/2;half=(hi-lo)/2;v=e['speed']
    default=[-.1,0.,0.,.2,-.1,0.][int(joint[1:])-1]
    rows=[]
    def add(group,name,c,a,f0,f1=None,duration=16.,phase=0.,harmonics=(1.,),requires=()):
        wave=Wave(joint=joint,amplitude=a,f0=f0,f1=f0 if f1 is None else f1,
                  duration=duration,before=2.,after=2.,taper=3.,phase=phase,harmonics=harmonics)
        rows.append(dict(name=f'{group:02d}_{name}',family=str(int(joint[1:])),group=group,
                         role='holdout' if group==7 else 'repeatability' if group==6 else 'fit',
                         center_rad=c,wave=wave,requires_completed=list(requires)))
    add(1,'reference',default,.05,2.)
    for k,c in enumerate(np.linspace(lo+.07,hi-.07,3)):
        add(2,f'workpoint_{k+1}',float(c),.025,.5)
    add(3,'range_chirp',center,half,.2,.8,duration=24.)
    f=max(2.,v/(2*np.pi*.9*half))
    assert f<=4.
    for k,fraction in enumerate((.35,.65,1.)):
        dependency=() if k==0 else (f'04_speed_{k}',)
        add(4,f'speed_{k+1}',center,v*fraction/(2*np.pi*f),f,requires=dependency)
    for k,frequency in enumerate((1/0.6,3.,4.)):
        fraction=.60 if joint.endswith('4') and frequency==4. else .72
        amplitude=min(.9*half,fraction*v/(2*np.pi*frequency))
        add(5,f'frequency_{k+1}',center,amplitude,frequency)
    harmonic=(1.,.2,.1);factor=sum((i+1)*w for i,w in enumerate(harmonic))/sum(harmonic)
    add(5,'multisine',center,min(.85*half,.85*v/(2*np.pi*1.3*factor)),1.3,harmonics=harmonic,duration=24.)
    add(6,'repeat_reference',default,.05,2.)
    add(6,'repeat_fast',center,v/(2*np.pi*f),f,requires=('04_speed_3',))
    add(7,'holdout_chirp',center+.02,.82*half,.35,min(2.7,.85*v/(2*np.pi*.82*half)),duration=24.,phase=.7)
    ff=min(4.,f+.27)
    add(7,'holdout_fast',center-.02,.96*v/(2*np.pi*ff),ff,duration=20.,phase=np.pi/2,requires=('04_speed_3',))
    add(7,'holdout_multisine',center+.01,min(.8*half,.8*v/(2*np.pi*1.5*factor)),1.5,
        harmonics=harmonic,duration=24.,phase=1.1)
    return rows


def build_plan():
    plan=dict(format=PROFILE,execution_status='requires_preparation_and_operator_buttons',
        joint_order=list(NAMES),
        fixture='suspended_operator_steadies_waist',base_motion_handling='record_only',
        support={'right_tests':'L2 +90 degrees','left_tests':'R2 -90 degrees'},
        support_degrees={'left_tests':-90,'right_tests':90},
        fit_groups=list(range(1,7)),validation_group=7,dt=DT,
        return_seconds=4.,return_feedback_velocity_limit=3.,
        physical_pd_and_torque_limits_changed=False,
        envelopes=ENVELOPES,subrecords=[],
        limitations=['No known-load equipment: output torque envelope is not calibrated.',
                     'Actual measured speed/angle coverage and independent replay must be checked after collection.',
                     'V8 loaded walking/turning/stopping/slope validation remains a separate required stage.'])
    for joint in plan['joint_order']:
        steps=rows_for(joint)
        lo,hi=ENVELOPES[int(joint[1:])]['clearance'];check_window(steps,lo,hi)
        for step in steps:
            w=step['wave'];t=np.arange(0,w.total+DT/2,DT);q=step['center_rad']+w.offset(t)
            velocity=np.gradient(q,DT);acc=np.gradient(velocity,DT)
            plan['subrecords'].append(dict(joint=joint,**to_json(step),
                target_range_rad=[float(q.min()),float(q.max())],
                target_peak_speed=float(abs(velocity).max()),target_peak_acceleration=float(abs(acc).max())))
    plan['nominal_seconds_per_joint']={j:sum(s['wave']['duration']+s['wave']['before']+s['wave']['after']+11
                                             for s in plan['subrecords'] if s['joint']==j) for j in plan['joint_order']}
    return plan


def load_plan(joint,*,fast_mock=False):
    if fast_mock:raise ValueError('This campaign keeps the exact physical trajectories in tests')
    plan=json.loads(PLAN_PATH.read_text())
    if plan['format']!=PROFILE or joint not in plan['joint_order']:raise ValueError('Wrong campaign plan')
    rows=[]
    for item in plan['subrecords']:
        if item['joint']==joint:
            row=copy.deepcopy(item);row['wave']=Wave(**row['wave']);rows.append(row)
    if not rows or {s['group'] for s in rows}!=set(range(1,8)):raise ValueError('Incomplete campaign')
    return plan,rows


def fingerprint():return hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()


def check_window(steps,lower,upper):
    joint=steps[0]['wave'].joint;j=NAMES.index(joint);model=joint_limits()[j]
    if not np.isfinite([lower,upper]).all() or lower>=upper or lower<model[0] or upper>model[1]:
        raise ValueError('Invalid inspected model-joint window')
    for s in steps:
        if s['center_rad']-s['wave'].amplitude<lower or s['center_rad']+s['wave'].amplitude>upper:
            raise ValueError('Window does not cover '+s['name'])
    q0=[-.1,0,0,.2,-.1,0][j%6]
    if not lower<=q0<=upper:raise ValueError('Window excludes default return posture')


def contract():
    cfg,run,root=load_settings(ROOT/'deploy/rl_real_py/configs/common.yaml');check_multi_pd(cfg)
    dep=yaml.safe_load((run/'params/deploy.yaml').read_text());order=[dep['joint_names'].index('joint_'+n) for n in NAMES]
    if cfg['joint_index_in_real']!=NAMES or cfg['hardware']['joint_command_space']!='model_joint':
        raise ValueError('Unexpected hardware joint convention')
    expected_kp=[300.]*5+[50.];expected_kd=[5.]*5+[1.]
    if not np.array_equal(np.array(dep['stiffness'])[order],expected_kp*2) or not np.array_equal(np.array(dep['damping'])[order],expected_kd*2):
        raise ValueError('Hardware PD changed')
    # Frozen nominal dynamics describe the original experiment contract only;
    # candidate PACE values are supplied independently when fitting/replaying.
    result=dict(stiffness=expected_kp*2,damping=expected_kd*2,armature=([.0509]*5+[.00219])*2,
        friction=([.5]*5+[0.])*2,dynamic_friction=([.5]*5+[0.])*2,viscous_friction=([0.]*5+[.54])*2,
        effort=([26.]*5+[5.8])*2,default_joint_pos=[-.1,0.,0.,.2,-.1,0.]*2,joint_names=NAMES,
        dt=DT,joint_command_space='model_joint',encoder_bias=[0.]*12,topics=cfg['topics'],hardware=cfg['hardware'])
    paths=[ROOT/'deploy/control_ws/src/armcontrol/config/motors.yaml',
           ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196/w1196.usd']
    result['hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return result


def guard_profile(joint,wave=None,running=False):
    if not running:return dict(active_velocity_rad_s=3.,active_tracking_error_rad=.12,other_velocity_rad_s=3.,other_tracking_error_rad=.12)
    e=ENVELOPES[int(joint[1:])];peak=wave.peak_speed()
    # The retained full-leg hip fit predicts ~0.36 rad lag at 3.5 rad/s.
    # This is an experimental tracking allowance, not a gain/torque change.
    error_slope=.12 if joint.endswith('1') else .05
    # Use the joint's full feedback allowance for every sweep. The former
    # demand-scaled 2.315 rad/s L2 gate stopped measured 2.319 rad/s overshoot.
    # L6 completed 65% speed: gain .814 / phase lag 36 ms. Extrapolated
    # full-amplitude error .195 rad + one 5 ms target step (~.030 rad)
    # leaves only .025 rad headroom under .25. R6 now has its own measured
    # 65% speed gain .896 / lag 31 ms (full-amplitude extrapolation .175 rad),
    # and rejected a .206 rad candidate with .177 rad published-target error.
    # This is an acquisition allowance, not a PD or trajectory change.
    error_cap=.25 if joint.endswith('6') else e['error']
    return dict(active_velocity_rad_s=RUNTIME_VELOCITY_CAPS[int(joint[1:])],
                active_tracking_error_rad=min(error_cap,.12+error_slope*max(peak-.8,0.)),
                other_velocity_rad_s=1.5,other_tracking_error_rad=.12)


class Controller(PreviousController):
    def __init__(self,joint,cfg,lower,upper,*,fast_mock=False):
        self.plan,self.steps=load_plan(joint,fast_mock=fast_mock);check_window(self.steps,lower,upper)
        self.joint=joint;self.j=NAMES.index(joint);self.cfg=cfg;self.lower=lower;self.upper=upper
        self.support_joint='R2' if joint.startswith('L') else 'L2'
        self.support_degrees=self.plan['support_degrees']['left_tests' if joint.startswith('L') else 'right_tests']
        self.prepared=support_pose(cfg,self.support_degrees,joint=self.support_joint)
        self.center=self.prepared.copy();self.target=None;self.state='waiting';self.reason=None
        self.index=0;self.completed=[];self.events=[];self.previous=[];self.released=False
        self.motion_start=None;self.stable_since=None;self.transition_start=None;self.transition_initial=None
        self.pause_start=None;self.started=None;self.last_tick=None;self.first_transition=False
        self.model_limits=joint_limits();self.transition_seconds=4.;self.stable_seconds=2.;self.pause_seconds=5.
        self.fast_mock=False;self.limits=guard_profile(joint)

    def record_metadata(self):
        return dict(runtime_guard_revision=RUNTIME_GUARD_REVISION,
            tracking_guard_revision='ankle_measured_lag_allowance_20261107',
            preparation_recovery=dict(revision='L6_initial_R4_inward_recovery_20261107',
                joint='R4' if self.joint=='L6' else None,
                lower_rad=-.10 if self.joint=='L6' else None,
                scope='L6 initial preparation only; no sweep limit change'),
            settling_guard=dict(revision=SETTLING_GUARD_REVISION,
                active_position_tolerance_rad=.06 if self.joint.endswith('6') else .03,
                other_position_tolerance_rad=.03,velocity_tolerance_rad_s=SETTLING_VELOCITY_TOLERANCE,
                required_stable_seconds=self.stable_seconds))

    def settled(self,latest):
        tolerance=np.full(12,.03)
        # The ankle has a measured 0.042 rad static offset at the
        # -0.21 rad workpoint. Keep the original target and record actual q;
        # permit that offset only on the actively tested ankle.
        if self.joint.endswith('6'):tolerance[self.j]=.06
        # Nov 9 R1 preparation held every joint within .028 rad, but velocity
        # feedback excursions repeatedly reset the original .05 rad/s timer.
        # Retain the position check and two-second dwell; this is only the
        # arrival test, not a change to moving feedback guards or trajectories.
        return (np.all(abs(np.asarray(latest['joint']['q'])-self.center)<=tolerance)
                and np.max(abs(np.asarray(latest['joint']['dq'])))<=SETTLING_VELOCITY_TOLERANCE)

    def check(self,latest,now,*,joy=True):
        reason=super().check(latest,now,joy=joy)
        if reason in ('joint velocity','active joint velocity','non-test joint velocity'):
            dq=np.asarray(latest['joint']['dq'])
            bounds=np.full(12,self.limits['other_velocity_rad_s']);bounds[self.j]=self.limits['active_velocity_rad_s']
            j=int(np.argmax(abs(dq)-bounds))
            return f'{NAMES[j]} joint velocity {abs(dq[j]):.3f} > {bounds[j]:.3f} rad/s'
        return reason

    def transition(self,now,goal,*,first=False,final=False):
        super().transition(now,goal,first=first,final=final)
        self.limits=guard_profile(self.joint)

    def start_record(self,now,latest):
        goal=self.prepared.copy();goal[self.j]=self.step['center_rad']
        if not np.allclose(self.center,goal,atol=1e-9,rtol=0):
            # A resumed sequence still prepares the default posture on LB+START.
            # START then transitions to the first remaining record's workpoint.
            self.transition(now,goal)
            return
        self.state='running';self.motion_start=now;self.limits=guard_profile(self.joint,self.step['wave'],True)
        self.emit('record_started',now,center=self.center.tolist(),base_quaternion=latest['imu']['quaternion'],
                  initial_q=latest['joint']['q'],initial_dq=latest['joint']['dq'],limits=self.limits)


def completed_records(source,joint,*,synthetic=False,_seen=None):
    """Verify completed raw subrecords, including an explicit resume chain."""
    from dataset import convert
    source=Path(source).resolve();seen=set() if _seen is None else _seen
    if source in seen:raise ValueError('Cyclic resume chain')
    seen.add(source);seq=json.loads((source/'sequence.json').read_text())
    if seq['format']!=PROFILE or seq['joint']!=joint or seq['plan_sha256']!=fingerprint() or seq['synthetic']!=synthetic:
        raise ValueError('Resume source identity/plan mismatch')
    if seq['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        cmd=Path('/proc')/str(seq['pid'])/'cmdline'
        if cmd.exists() and b'coverage_collect.py' in cmd.read_bytes():
            raise ValueError('Close the prior collector before resuming')
    result={}
    if seq.get('resume_source'):
        result.update(completed_records(seq['resume_source'],joint,synthetic=synthetic,_seen=seen))
    expected={s['name']:s for s in load_plan(joint)[1]}
    for entry in seq['groups']:
        if entry['status']!='complete':continue
        name=entry['directory'];folder=source/name
        if name not in expected or name in result or folder.resolve().parent!=source:
            raise ValueError('Duplicate/outside/unknown record')
        m=json.loads((folder/'manifest.json').read_text());s=expected[name]
        if m['plan_sha256']!=fingerprint() or m['chirp']!=json.loads(json.dumps(asdict(s['wave']))):
            raise ValueError('Recorded trajectory does not match frozen plan')
        if m['sequence']['group']!=s['group'] or m['sequence']['role']!=s['role']:
            raise ValueError('Recorded data role mismatch')
        if not np.isclose(m['center'][NAMES.index(joint)],s['center_rad'],atol=1e-9,rtol=0):
            raise ValueError('Recorded workpoint mismatch')
        data=convert(folder,allow_base_motion=True)
        if data['active_joint']!=joint or data['source']!=('mock_interface' if synthetic else 'real_robot'):
            raise ValueError('Recorded joint/source mismatch')
        result[name]=dict(directory=str(folder),raw_sha256=data['quality']['raw_sha256'],group=s['group'],role=s['role'])
    return result


def resume_controller(engine,source,*,synthetic=False):
    done=completed_records(source,engine.joint,synthetic=synthetic)
    for record in done.values():
        previous=json.loads((Path(record['directory'])/'manifest.json').read_text())['contract']
        for key in ('stiffness','damping','effort','default_joint_pos','joint_names','dt',
                    'joint_command_space','encoder_bias','hashes'):
            if previous[key]!=engine.cfg[key]:raise ValueError('Resume hardware contract changed: '+key)
    engine.steps=[s for s in engine.steps if s['name'] not in done]
    if not engine.steps:raise ValueError('This joint is already complete')
    engine.completed=list(done)
    return done


def verify_readiness():
    d=json.loads(READINESS.read_text())
    if not d['offline_prepared'] or d['plan_sha256']!=fingerprint():raise ValueError('Campaign preparation missing or changed')
    for path,sha in d['source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:raise ValueError('Prepared source changed: '+path)
    return d


if __name__=='__main__':
    plan=build_plan();PLAN_PATH.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'plan':str(PLAN_PATH),'records':len(plan['subrecords']),
                      'minutes':sum(plan['nominal_seconds_per_joint'].values())/60},indent=2))
