"""Exact-plan virtual time, faults, data roles and conversion; no physical I/O."""
import json
from pathlib import Path
import numpy as np
import pytest
from coverage_campaign import Controller, Wave, ENVELOPES, contract, load_plan, check_window, fingerprint, completed_records, resume_controller, PROFILE
from highspeed import Controller as LegacyController
from protocol import NAMES, support_selection
from dataset import convert, check_dataset_use
from replay_support import replay_inputs


def feedback(t,q,buttons=None):
    return dict(joint=dict(t=t,q=q.tolist(),dq=[0.]*12),
        imu=dict(t=t,quaternion=[1.,0.,0.,0.],omega=[1.,.8,.6]),
        health=dict(t=t,values=[[.001,1.,30.,25.]]*12),
        joy=dict(t=t,buttons=[0]*15 if buttons is None else buttons,axes=[0.]*6))


def drive(joint,case='normal',legacy=False,resume=None):
    cfg=contract();e=ENVELOPES[int(joint[1:])]
    controller=LegacyController(joint,cfg,.1,1.15) if legacy else Controller(joint,cfg,*e['clearance'])
    inherited=resume_controller(controller,resume,synthetic=True) if resume else {}
    q=np.array(cfg['default_joint_pos']);ready=None;events=[];triggered=False
    for k in range(40000):
        t=k*.02;buttons=[0]*15
        if 2.2<t<2.4:buttons[6]=buttons[9]=1
        if controller.state=='ready' and ready is None:ready=t
        if ready is not None and .3<t-ready<.5:buttons[6]=1
        if controller.target is not None:q=controller.target.copy()
        latest=feedback(t,q,buttons);unique=True
        if controller.index==2 and controller.state=='running' and case!='normal':
            triggered=True
            if case=='B':buttons[1]=1
            elif case=='joint_loss':latest['joint']['t']=t-.2
            elif case=='joy_loss':latest['joy']['t']=t-.5
            elif case=='motor_fault':latest['health']['values'][0][1]=0
            elif case=='temperature':latest['health']['values'][0][2]=66
            elif case=='other_speed':latest['joint']['dq'][(controller.j+1)%12]=2
            elif case=='active_speed':latest['joint']['dq'][controller.j]=controller.limits['active_velocity_rad_s']+.01
            elif case=='competing':unique=False
        events.extend(controller.tick(t,latest,unique=unique))
        if controller.state in ('complete','aborted'):break
    if case=='normal':
        assert controller.state=='complete',(joint,controller.reason)
        assert len(controller.completed)==len(controller.steps)+len(inherited)
        np.testing.assert_allclose(controller.target,controller.prepared)
        starts=[x for x in events if x['kind']=='record_started']
        assert starts[0]['t']>ready and len(starts)==len(controller.steps)
        for step,start in zip(controller.steps,starts):
            assert start['center'][controller.j]==step['center_rad']
            assert (step['group']==7)==(step['role']=='holdout')
    else:
        assert triggered and controller.state=='aborted' and len(controller.completed)==2
        target=controller.target.copy();controller.tick(t+.02,feedback(t+.02,q))
        np.testing.assert_array_equal(target,controller.target)
    return controller


@pytest.mark.parametrize('joint',NAMES)
def test_full_exact_plan_all_joints(joint):
    c=drive(joint)
    assert len(c.steps)==17
    assert c.transition_seconds==4
    assert c.support_degrees==(-90 if joint.startswith('L') else 90)
    expected=np.array(c.cfg['default_joint_pos']);expected[NAMES.index(c.support_joint)]=np.deg2rad(c.support_degrees)
    np.testing.assert_allclose(c.prepared,expected)


@pytest.mark.parametrize('case',['B','joint_loss','joy_loss','motor_fault','temperature','other_speed','active_speed','competing'])
def test_faults_stop_without_auto_continuation(case):drive('R5',case)


@pytest.mark.parametrize('joint',NAMES)
def test_every_joint_every_sweep_uses_full_velocity_allowance(joint):
    from coverage_campaign import guard_profile,RUNTIME_VELOCITY_CAPS
    cap=RUNTIME_VELOCITY_CAPS[int(joint[1:])]
    c=Controller(joint,contract(),*ENVELOPES[int(joint[1:])]['clearance'])
    for step in c.steps:
        c.limits=guard_profile(joint,step['wave'],True)
        assert c.limits['active_velocity_rad_s']==cap
        c.state='running';c.target=c.prepared.copy();c.target[c.j]=step['center_rad']
        latest=feedback(1.,c.target);latest['joint']['dq'][c.j]=cap-.001
        assert c.check(latest,1.) is None
        latest['joint']['dq'][c.j]=-cap-.001
        assert f'{joint} joint velocity' in c.check(latest,1.)
    latest=feedback(1.,c.target);latest['joint']['dq'][(c.j+1)%12]=1.51
    assert 'joint velocity' in c.check(latest,1.)
    c.limits=guard_profile(joint);c.state='waiting';latest=feedback(1.,c.target)
    latest['joint']['dq'][c.j]=3.01
    assert '3.010 > 3.000' in c.check(latest,1.)
    if joint=='L2':
        c.limits=guard_profile(joint,c.steps[9]['wave'],True)
        latest['joint']['dq'][c.j]=2.318683624267578
        assert c.check(latest,1.) is None


def test_old_highspeed_controller_still_runs():drive('L4',legacy=True)


@pytest.mark.parametrize('joint',['L6','R6'])
def test_ankle_settling_accepts_measured_static_offset_only(joint):
    c=Controller(joint,contract(),*ENVELOPES[6]['clearance'])
    c.center[c.j]=-.21;latest=feedback(1.,c.center)
    latest['joint']['q'][c.j]=-.16765785217285156
    latest['joint']['dq'][c.j]=-.010990142822265625
    assert c.settled(latest)
    latest['joint']['dq'][c.j]=.151
    assert not c.settled(latest)
    latest['joint']['dq'][c.j]=0.;latest['joint']['q'][c.j]=c.center[c.j]+.061
    assert not c.settled(latest)
    latest=feedback(1.,c.center);latest['joint']['q'][(c.j+1)%12]+=.031
    assert not c.settled(latest)
    assert c.stable_seconds==2.
    assert c.record_metadata()['settling_guard']['active_position_tolerance_rad']==.06


def test_other_joints_keep_original_settling_tolerance():
    c=Controller('L5',contract(),*ENVELOPES[5]['clearance']);latest=feedback(1.,c.center)
    latest['joint']['q'][c.j]+=.042
    assert not c.settled(latest)


def test_measured_hold_velocity_still_requires_position_and_two_second_dwell():
    c=Controller('R1',contract(),*ENVELOPES[1]['clearance'])
    c.state='settling';c.center=c.prepared.copy();c.target=c.center.copy()
    c.settling_start=0.;c.first_transition=True;c.final_transition=False
    for k in range(101):
        t=k*.02;latest=feedback(t,c.center)
        latest['joint']['q'][NAMES.index('L2')]-=.02334
        latest['joint']['dq'][NAMES.index('L2')]=-.0989
        latest['joint']['dq'][NAMES.index('L4')]=.0989
        c.tick(t,latest)
        assert c.state==('ready' if k==100 else 'settling')
    latest['joint']['dq'][NAMES.index('L4')]=.151
    assert not c.settled(latest)
    latest['joint']['dq'][NAMES.index('L4')]=.0989
    latest['joint']['q'][NAMES.index('L2')]=c.center[NAMES.index('L2')]+.031
    assert not c.settled(latest)


def test_contract_and_opposite_support():
    cfg=contract();assert cfg['stiffness']==([300.]*5+[50.])*2
    for n in NAMES:
        side,degrees=support_selection(n,'training',90 if n.startswith('R') else 0,-90 if n.startswith('L') else 0)
        assert side!=n and abs(degrees)==90
    with pytest.raises(ValueError):support_selection('L2','training',90,0)


def test_invalid_motion_rejected():
    with pytest.raises(ValueError):Wave(joint='L2',amplitude=.22,f0=4.,f1=4.)
    with pytest.raises(ValueError):Wave(joint='L4',amplitude=.6,f0=4.,f1=4.)
    with pytest.raises(ValueError):Wave(joint='R6',amplitude=.1,f0=2.,f1=2.,harmonics=(1.,-.2,.1))
    with pytest.raises(ValueError):check_window(load_plan('R5')[1],-.3,.1)


def synthetic_record(tmp_path,step,folded=True):
    cfg=contract();c=Controller('R5',cfg,*ENVELOPES[5]['clearance']);wave=step['wave']
    center=c.prepared.copy();center[c.j]=step['center_rad']
    center[1]=np.pi/2 if folded else 0.
    times=np.arange(-.01,wave.total+.02,.005);targets=np.stack([wave.target(center,t) for t in times])
    velocities=np.gradient(targets,.005,axis=0)
    manifest=dict(format_version=1,profile='w1196_coverage_v8_v1',status='complete',synthetic=True,
        contract=cfg,chirp=step['wave'].__dict__,motion_start=100.,motion_end=100.+wave.total,
        center=center.tolist(),base_quaternion=[1.,0.,0.,0.],plan_sha256=fingerprint(),
        sequence=dict(role=step['role'],group=step['group']),
        support_pose_override=dict(joint='L2',real_target_rad=np.pi/2,simulation_target_rad=0.))
    if not folded:manifest.pop('support_pose_override')
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with (tmp_path/'events.jsonl').open('w') as stream:
        for i,t in enumerate(times):
            events=[dict(kind='command',t=100.+t,q=targets[i].tolist()),
                    dict(kind='joint',t=100.+t,names=NAMES,q=targets[i].tolist(),dq=velocities[i].tolist()),
                    dict(kind='imu',t=100.+t,quaternion=[1.,0.,0.,0.],omega=[.5,0.,0.]),
                    dict(kind='health',t=100.+t,values=[[.001,1.,30.,25.]]*12)]
            stream.writelines(json.dumps(e)+'\n' for e in events)
    return convert(tmp_path,allow_base_motion=True)


def test_multisine_converter_holdout_and_real_support_preserved(tmp_path):
    d=synthetic_record(tmp_path,load_plan('R5')[1][-1],folded=True)
    assert d['source']=='mock_interface' and d['dataset_use']=='validation'
    assert not d['quality']['fixed_base_accepted']
    with pytest.raises(ValueError):check_dataset_use(d,'fit')
    original=d['des_dof_pos'].copy();target,_,_=replay_inputs(d)
    np.testing.assert_array_equal(d['des_dof_pos'],original)
    assert np.allclose(target[:,1],0) and np.allclose(original[:,1],np.pi/2)


def test_default_support_needs_no_simulation_override(tmp_path):
    d=synthetic_record(tmp_path,load_plan('R5')[1][-1],folded=False)
    assert 'support_pose_override' not in d
    target,_,_=replay_inputs(d)
    np.testing.assert_array_equal(target,d['des_dof_pos'])
    assert np.allclose(target[:,1],0)


def test_resume_verifies_raw_and_starts_at_correct_workpoint(tmp_path):
    step=load_plan('R5')[1][0];folder=tmp_path/step['name'];folder.mkdir()
    synthetic_record(folder,step)
    seq=dict(format=PROFILE,joint='R5',plan_sha256=fingerprint(),synthetic=True,pid=0,
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        groups=[dict(directory=step['name'],status='complete')])
    (tmp_path/'sequence.json').write_text(json.dumps(seq))
    with pytest.raises(ValueError,match='mismatch'):completed_records(tmp_path,'R5')
    assert list(completed_records(tmp_path,'R5',synthetic=True))==[step['name']]
    from audit_coverage_campaign import audit
    report=audit([tmp_path],synthetic=True)
    assert report['accepted_records']==1 and len(report['joints']['R5']['missing'])==16
    assert len(report['joints']['L1']['missing'])==17
    assert not report['collection_complete'] and not report['ready_for_v8_training']
    controller=drive('R5',resume=tmp_path)
    assert len(controller.completed)==17 and len(controller.steps)==16
    cfg=contract();cfg['stiffness'][0]+=1
    with pytest.raises(ValueError,match='contract changed'):
        resume_controller(Controller('R5',cfg,*ENVELOPES[5]['clearance']),tmp_path,synthetic=True)
    seq['resume_source']=str(tmp_path);(tmp_path/'sequence.json').write_text(json.dumps(seq))
    with pytest.raises(ValueError,match='Cyclic'):completed_records(tmp_path,'R5',synthetic=True)


def test_marginal_coverage_requires_measured_bidirectional_duration():
    from audit_coverage_campaign import stats
    sample=dict(q_p01_p99_rad=[-.1,.1],target_p01_p99_rad=[-.1,.1],speed_abs_p95_p99_max=[.5,1.,2.])
    ref=dict(walking=dict(v6=dict(all_prefall=sample),colleague=dict(all_prefall=sample)))
    q=np.tile(np.linspace(-.2,.2,1000)[:,None],(1,12));v=np.ones_like(q)*1.1
    d=dict(dof_pos=q,des_dof_pos=q,dof_vel=v)
    assert not stats([d],'R5',ref)['coverage_pass']
    v[500:]=-1.1
    assert stats([d],'R5',ref)['coverage_pass']
