"""Synchronized L1/R1 counter-motion; all commands are in model-joint space."""
from dataclasses import dataclass,asdict
import copy,hashlib,json
import numpy as np
from protocol import ROOT,NAMES,DT,Guards,guard_reason
from highspeed import Controller as StateMachine,joint_limits,to_json
from coverage_campaign import Wave as SingleWave,rows_for,contract,guard_profile,RUNTIME_GUARD_REVISION

PROFILE='w1196_paired_hips_v1'
JOINT_CHOICES=['L1R1']
SUPPORTS_RESUME=True
ACTIVE=[NAMES.index('L1'),NAMES.index('R1')]
PLAN_PATH=ROOT/'tools/w1196_pace/plans/w1196_paired_hips.json'
READINESS=ROOT/'reports/w1196_pace_paired_hips_20261107/readiness.json'
PIVOT=-.1


@dataclass(frozen=True)
class Wave(SingleWave):
    def __post_init__(self):
        super().__post_init__()
        if self.joint!='L1':raise ValueError('Paired waveform is anchored to L1')

    def target(self,center,t):
        q=super().target(center,t)
        q[ACTIVE[1]]-=self.offset(t)
        return q


def build_plan():
    steps=[]
    for source in rows_for('L1'):
        step=copy.deepcopy(source);step['wave']=Wave(**asdict(step['wave']))
        step['right_center_rad']=2*PIVOT-step['center_rad']
        steps.append(to_json(step))
    return dict(format=PROFILE,joint='L1R1',active_joints=['L1','R1'],
        fixture='suspended_operator_steadies_waist',
        target_rule='q_L1=c_L1+offset(t); q_R1=2*(-0.1)-q_L1',
        joint_command_space='model_joint',motor_direction_handled_by_driver=True,
        default_joint_pos=[-.1,0,0,.2,-.1,0]*2,
        left_target_range_rad=[-.65,.30],right_target_range_rad=[-.50,.45],
        suggested_clearance_both_rad=[-.90,.55],
        base_motion_handling='record_only',return_seconds=4.,fit_groups=[1,2,3,4,5,6],validation_group=7,
        baseline=dict(robot_path='resources/paired_hips_reference',
            actual_fixture='table_supported_hand_pressed',active_joints=['L1'],R2_degrees=-90,
            provenance='Operator clarification after collection; annotation does not replace raw manifests'),
        comparison_limitations=['Fixture, contralateral posture and number of moving joints all change.',
            'Opposed targets do not guarantee cancellation of actual joint motion or external forces.',
            'Coupled records must replay both joints; never freeze the second joint for a single-joint fit.'],
        subrecords=steps)


def fingerprint():return hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()


def load_plan(joint,*,fast_mock=False):
    if joint!='L1R1' or fast_mock:raise ValueError('Exact L1/R1 paired plan required')
    plan=json.loads(PLAN_PATH.read_text())
    if plan['format']!=PROFILE:raise ValueError('Wrong paired plan')
    steps=copy.deepcopy(plan['subrecords'])
    for step in steps:step['wave']=Wave(**step['wave'])
    if len(steps)!=17 or {s['group'] for s in steps}!=set(range(1,8)):raise ValueError('Incomplete paired plan')
    return plan,steps


def check_window(steps,lower,upper):
    model=joint_limits()
    if not np.isfinite([lower,upper]).all() or lower>=upper:raise ValueError('Invalid paired clearance')
    for j in ACTIVE:
        if lower<model[j,0] or upper>model[j,1]:raise ValueError('Clearance outside '+NAMES[j]+' model limits')
    if not lower<=PIVOT<=upper:raise ValueError('Default hip posture outside window')
    for s in steps:
        for center in (s['center_rad'],s['right_center_rad']):
            if center-s['wave'].amplitude<lower or center+s['wave'].amplitude>upper:
                raise ValueError('Window does not contain both trajectories: '+s['name'])


class Controller(StateMachine):
    def __init__(self,joint,cfg,lower,upper,*,fast_mock=False):
        self.plan,self.steps=load_plan(joint,fast_mock=fast_mock);check_window(self.steps,lower,upper)
        self.joint=joint;self.j=ACTIVE[0];self.cfg=cfg;self.lower=lower;self.upper=upper
        self.support_joint='R2';self.support_degrees=0
        self.prepared=np.array(cfg['default_joint_pos'],float)
        if not np.allclose(self.prepared,self.plan['default_joint_pos']):raise ValueError('Unexpected paired preparation')
        self.center=self.prepared.copy();self.target=None;self.state='waiting';self.reason=None
        self.index=0;self.completed=[];self.events=[];self.previous=[];self.released=False
        self.motion_start=None;self.stable_since=None;self.transition_start=None;self.transition_initial=None
        self.pause_start=None;self.started=None;self.last_tick=None;self.first_transition=False
        self.model_limits=joint_limits();self.transition_seconds=4.;self.stable_seconds=2.;self.pause_seconds=5.
        self.fast_mock=False;self.limits=guard_profile('L1')
        self.startup_description='L1/R1 同时反向；两腿 2 号关节均回 0°；LB+START 4秒回位，松开再 START；B 同时中断两侧。'

    def transition(self,now,goal,*,first=False,final=False):
        goal=goal.copy()
        if not first and not final:goal[ACTIVE[1]]=2*PIVOT-goal[ACTIVE[0]]
        super().transition(now,goal,first=first,final=final)
        self.limits=guard_profile('L1')

    def start_record(self,now,latest):
        goal=self.prepared.copy();goal[ACTIVE]=[self.step['center_rad'],self.step['right_center_rad']]
        if not np.allclose(self.center,goal,atol=1e-9,rtol=0):self.transition(now,goal);return
        self.state='running';self.motion_start=now;self.limits=guard_profile('L1',self.step['wave'],True)
        self.emit('record_started',now,center=self.center.tolist(),base_quaternion=latest['imu']['quaternion'],
            initial_q=latest['joint']['q'],initial_dq=latest['joint']['dq'],limits=self.limits)

    def record_metadata(self):
        return dict(active_joints=['L1','R1'],coupled_excitation=True,
            target_rule=self.plan['target_rule'],experiment_condition=self.plan['fixture'],
            comparison_baseline=self.plan['baseline'],fit_requires_coupled_replay=True,
            runtime_guard_revision=RUNTIME_GUARD_REVISION)

    def check(self,latest,now,*,joy=True):
        limits=self.limits
        reason=guard_reason(latest,now,None,Guards(max_velocity=max(limits['other_velocity_rad_s'],limits['active_velocity_rad_s'])),require_joy=joy)
        if reason=='joint velocity':
            dq=np.asarray(latest['joint']['dq'])
            bounds=np.full(12,limits['other_velocity_rad_s']);bounds[ACTIVE]=limits['active_velocity_rad_s']
            j=int(np.argmax(abs(dq)-bounds))
            return f'{NAMES[j]} joint velocity {abs(dq[j]):.3f} > {bounds[j]:.3f} rad/s'
        if reason:return reason
        q=np.asarray(latest['joint']['q']);dq=np.asarray(latest['joint']['dq']);other=np.ones(12,dtype=bool);other[ACTIVE]=False
        preparing=self.state=='waiting' or (self.first_transition and self.state in ('positioning','settling'))
        margin=np.full(12,.02)
        if preparing:margin[[5,11]]=.1
        outside=np.flatnonzero((q<self.model_limits[:,0]-margin)|(q>self.model_limits[:,1]+margin))
        if len(outside):return NAMES[int(outside[0])]+' outside model range'
        if np.max(abs(dq[other]))>limits['other_velocity_rad_s']:
            j=int(np.flatnonzero(other)[np.argmax(abs(dq[other]))])
            return f'{NAMES[j]} non-test joint velocity {abs(dq[j]):.3f} > {limits["other_velocity_rad_s"]:.3f} rad/s'
        for j in ACTIVE:
            if abs(dq[j])>limits['active_velocity_rad_s']:
                return f'{NAMES[j]} active joint velocity {abs(dq[j]):.3f} > {limits["active_velocity_rad_s"]:.3f} rad/s'
            if not preparing and not self.lower<=q[j]<=self.upper:return NAMES[j]+' outside inspected window'
        if self.target is not None:
            error=abs(q-self.target)
            if np.max(error[other])>limits['other_tracking_error_rad']:return 'non-test joint tracking error'
            for j in ACTIVE:
                if error[j]>limits['active_tracking_error_rad']:return NAMES[j]+' active joint tracking error'
        return None


def completed_records(source,joint='L1R1',*,synthetic=False,require_closed=False,_seen=None):
    """Resolve immutable completed subrecords across explicit resume directories."""
    from pathlib import Path
    from dataset import convert
    source=Path(source).resolve();seen=set() if _seen is None else _seen
    if source in seen:raise ValueError('Cyclic paired resume source')
    seen.add(source);seq=json.loads((source/'sequence.json').read_text())
    if seq['format']!=PROFILE or seq['joint']!=joint or seq['plan_sha256']!=fingerprint() or seq['synthetic']!=synthetic:
        raise ValueError('Paired resume identity/plan/source mismatch')
    if require_closed and seq['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        proc=Path('/proc')/str(seq['pid'])
        if proc.exists() and b'paired_collect.py' in proc.joinpath('cmdline').read_bytes():
            raise ValueError('Close the prior paired collector before resuming')
    result={}
    if seq.get('resume_source'):
        if seq.get('resume_source_relative'):previous=(source/seq['resume_source_relative']).resolve()
        else:
            previous=Path(seq['resume_source'])
            if not previous.exists():previous=source.parent/previous.name
        result.update(completed_records(previous,joint,synthetic=synthetic,require_closed=require_closed,_seen=seen))
        for name,item in seq.get('inherited_completed_records',{}).items():
            if name not in result or result[name]['raw_sha256']!=item['raw_sha256']:
                raise ValueError('Inherited paired raw data changed: '+name)
    expected={s['name']:s for s in load_plan(joint)[1]}
    for entry in seq['groups']:
        if entry['status']!='complete':continue
        name=entry['directory'];folder=source/name
        if name not in expected or name in result or folder.resolve().parent!=source:
            raise ValueError('Duplicate/outside/unknown paired subrecord')
        m=json.loads((folder/'manifest.json').read_text());s=expected[name]
        if m.get('plan_sha256')!=fingerprint() or m['chirp']!=json.loads(json.dumps(asdict(s['wave']))):
            raise ValueError('Paired waveform does not match frozen plan')
        if m['sequence']['group']!=s['group'] or m['sequence']['role']!=s['role']:
            raise ValueError('Paired group/role mismatch')
        if not np.allclose(np.array(m['center'])[ACTIVE],[s['center_rad'],s['right_center_rad']],atol=1e-9,rtol=0):
            raise ValueError('Paired workpoint mismatch')
        data=convert(folder,allow_base_motion=True)
        if data.get('active_joints')!=['L1','R1'] or data['source']!=('mock_interface' if synthetic else 'real_robot'):
            raise ValueError('Paired raw identity mismatch')
        result[name]=dict(directory=str(folder),raw_sha256=data['quality']['raw_sha256'],
            manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),group=s['group'],role=s['role'])
    return result


def resume_controller(engine,source,*,synthetic=False):
    from pathlib import Path
    done=completed_records(source,engine.joint,synthetic=synthetic,require_closed=True)
    for entry in done.values():
        previous=json.loads((Path(entry['directory'])/'manifest.json').read_text())['contract']
        for key in ('stiffness','damping','effort','default_joint_pos','joint_names','dt','joint_command_space','encoder_bias','hashes'):
            if previous[key]!=engine.cfg[key]:raise ValueError('Paired hardware contract changed: '+key)
    engine.steps=[s for s in engine.steps if s['name'] not in done]
    if not engine.steps:raise ValueError('Paired sequence already complete')
    engine.completed=list(done)
    if any(name not in done for name in engine.steps[0]['requires_completed']):raise ValueError('Missing paired prerequisite')
    engine.startup_description+=f" 已保留 {len(done)} 段；从 {engine.steps[0]['name']} 开始，剩余 {len(engine.steps)} 段。"
    return done


def verify_readiness():
    d=json.loads(READINESS.read_text())
    if not d['offline_prepared'] or d['plan_sha256']!=fingerprint():raise ValueError('Paired preparation missing/changed')
    for name,sha in d['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError('Prepared paired source changed: '+name)
    return d


if __name__=='__main__':
    PLAN_PATH.write_text(json.dumps(build_plan(),ensure_ascii=False,indent=2)+'\n')
    check_window(load_plan('L1R1')[1],-.90,.55)
    print(PLAN_PATH)
