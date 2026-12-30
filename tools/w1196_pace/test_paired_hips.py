import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pytest
from paired_hips import Controller,Wave,contract,load_plan,PROFILE,ACTIVE,PIVOT,fingerprint,completed_records,resume_controller
from test_coverage_campaign import feedback
from dataset import convert,check_dataset_use
from replay_support import replay_inputs


def run_exact(c):
    cfg=c.cfg;q=np.array(cfg['default_joint_pos']);ready=None;starts=[];prior=len(c.completed)
    # Start from the previous single-joint folded posture to exercise unfolding.
    q[7]=-np.pi/2
    for k in range(40000):
        t=k*.02;b=[0]*15
        if 2.2<t<2.4:b[6]=b[9]=1
        if c.state=='ready' and ready is None:ready=t
        if ready is not None and .3<t-ready<.5:b[6]=1
        if c.target is not None:q=c.target.copy()
        events=c.tick(t,feedback(t,q,b))
        starts.extend(e for e in events if e['kind']=='record_started')
        if c.target is not None:
            assert abs(c.target[0]+c.target[6]-.0-2*PIVOT)<1e-9
            if not c.first_transition:assert c.target[1]==c.target[7]==0
        if c.state in ('complete','aborted'):break
    assert c.state=='complete',c.reason
    assert len(starts)==len(c.steps) and len(c.completed)==prior+len(c.steps)
    np.testing.assert_allclose(c.target,cfg['default_joint_pos'])
    for e,s in zip(starts,c.steps):
        assert abs(e['center'][0]+e['center'][6]+.2)<1e-9
        assert e['center'][0]==s['center_rad']
    assert [s['group'] for s in c.steps if s['role']=='holdout']==[7,7,7]
    return c


def test_full_sequence_and_default_posture():run_exact(Controller('L1R1',contract(),-.9,.55))


@pytest.mark.parametrize('joint',[0,6])
@pytest.mark.parametrize('fault',['speed','error','window'])
def test_either_hip_stops_both(joint,fault):
    c=Controller('L1R1',contract(),-.9,.55);c.target=c.prepared.copy();c.state='running';c.motion_start=0.;c.last_tick=.98
    latest=feedback(1.,c.target)
    if fault=='speed':latest['joint']['dq'][joint]=4.
    if fault=='error':latest['joint']['q'][joint]+=.2
    if fault=='window':latest['joint']['q'][joint]=.7
    old=c.target.copy();events=c.tick(1.,latest)
    assert c.state=='aborted' and c.reason
    np.testing.assert_array_equal(c.target,old)
    assert any(e['kind']=='aborted' for e in events)


@pytest.mark.parametrize('joint',[0,6])
def test_running_margin_accepts_observed_overshoot_but_keeps_guards(joint):
    c=Controller('L1R1',contract(),-.9,.55)
    c.index=next(i for i,s in enumerate(c.steps) if s['name']=='07_holdout_fast')
    c.center[ACTIVE]=[c.step['center_rad'],c.step['right_center_rad']]
    c.target=c.center.copy();latest=feedback(1.,c.target)
    c.start_record(1.,latest)
    assert c.state=='running' and c.limits['active_velocity_rad_s']==5.5
    latest['joint']['dq'][joint]=4.6703338623046875
    assert c.check(latest,1.) is None
    latest['joint']['dq'][joint]=-5.51
    assert f'{["L1","R1"][joint//6]} joint velocity 5.510 > 5.500' in c.check(latest,1.)
    latest['joint']['dq'][joint]=0.
    latest['joint']['dq'][1]=1.51
    assert 'L2 non-test joint velocity' in c.check(latest,1.)
    latest['joint']['dq'][1]=0.
    latest['joint']['q'][joint]+=c.limits['active_tracking_error_rad']+.001
    assert 'tracking error' in c.check(latest,1.)
    latest=feedback(1.,c.target)
    latest['health']['values'][joint][1]=0
    assert 'motor disabled' in c.check(latest,1.)
    latest=feedback(1.,c.target);latest['joint']['t']=0.
    assert 'stale joint' in c.check(latest,1.)
    c.transition(1.,c.prepared,first=True)
    latest=feedback(1.,c.target);latest['joint']['dq'][joint]=3.01
    assert '3.010 > 3.000' in c.check(latest,1.)


def make_raw(folder,group7=True):
    c=Controller('L1R1',contract(),-.9,.55);s=c.steps[-1 if group7 else 0];w=s['wave']
    center=c.prepared.copy();center[ACTIVE]=[s['center_rad'],s['right_center_rad']]
    times=np.arange(-.01,w.total+.02,.005);q=np.stack([w.target(center,t) for t in times]);dq=np.gradient(q,.005,axis=0)
    m=dict(format_version=1,profile=PROFILE,status='complete',synthetic=True,contract=c.cfg,chirp=asdict(w),
        plan_sha256=fingerprint(),
        motion_start=100.,motion_end=100.+w.total,center=center.tolist(),base_quaternion=[1.,0.,0.,0.],
        sequence=dict(role=s['role'],group=s['group']),**c.record_metadata())
    (folder/'manifest.json').write_text(json.dumps(m))
    with (folder/'events.jsonl').open('w') as f:
        for i,t in enumerate(times):
            for row in [dict(kind='command',q=q[i].tolist()),dict(kind='joint',names=c.cfg['joint_names'],q=q[i].tolist(),dq=dq[i].tolist()),
                dict(kind='imu',quaternion=[1.,0.,0.,0.],omega=[.5,0.,0.],acceleration_raw=[0.,0.,9.81]),
                dict(kind='health',values=[[.001,1.,30.,25.]]*12)]:f.write(json.dumps(dict(row,t=100.+t))+'\n')
    return folder


def test_paired_conversion_preserves_both_and_holdout(tmp_path):
    d=convert(make_raw(tmp_path),allow_base_motion=True)
    assert d['active_joints']==['L1','R1'] and 'active_joint' not in d
    assert d['imu_omega'].shape[1]==3 and d['dataset_use']=='validation'
    with pytest.raises(ValueError,match='Coupled'):check_dataset_use(d,'validate')
    with pytest.raises(ValueError,match='Held-out'):check_dataset_use(d,'fit',allow_coupled=True)
    check_dataset_use(d,'validate',allow_coupled=True)
    target,_,_=replay_inputs(d)
    np.testing.assert_array_equal(target,d['des_dof_pos'])
    assert np.max(abs(target[:,0]+target[:,6]+.2))<1e-8


def test_in_phase_record_cannot_masquerade_as_opposed(tmp_path):
    make_raw(tmp_path);rows=[json.loads(s) for s in (tmp_path/'events.jsonl').read_text().splitlines()]
    for row in rows:
        if row['kind']=='command':row['q'][6]=row['q'][0]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):convert(tmp_path,allow_base_motion=True)


def test_response_recovers_known_gain_and_phase_delay():
    from compare_paired_hips import response
    w=Wave(joint='L1',amplitude=.1,f0=2.,f1=2.,duration=16.,before=2.,after=2.,taper=3.)
    t=np.arange(0,w.total,.005);u=np.zeros((len(t),12));q=u.copy();u[:,0]=.1*np.sin(4*np.pi*t);q[:,0]=.075*np.sin(4*np.pi*(t-.025))
    d=dict(time=t,des_dof_pos=u,dof_pos=q,dof_vel=np.gradient(q,.005,axis=0),imu_omega=np.zeros((len(t),3)))
    result=response(d,'L1',w)['frequency_response'][0]
    assert result['amplitude_gain']==pytest.approx(.75,abs=1e-6)
    assert result['phase_delay_ms']==pytest.approx(25.,abs=1e-6)


def test_resume_keeps_raw_and_transitions_to_first_remaining_center(tmp_path):
    folder=tmp_path/'01_reference';folder.mkdir();make_raw(folder,group7=False)
    seq=dict(format=PROFILE,joint='L1R1',plan_sha256=fingerprint(),synthetic=True,pid=0,
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        groups=[dict(directory='01_reference',status='complete')])
    (tmp_path/'sequence.json').write_text(json.dumps(seq))
    with pytest.raises(ValueError,match='mismatch'):completed_records(tmp_path)
    before=(folder/'events.jsonl').read_bytes();c=Controller('L1R1',contract(),-.9,.55)
    kept=resume_controller(c,tmp_path,synthetic=True)
    assert list(kept)==['01_reference'] and c.steps[0]['name']=='02_workpoint_1'
    run_exact(c);assert len(c.completed)==17 and (folder/'events.jsonl').read_bytes()==before
    sibling=tmp_path/'resume';sibling.mkdir();child=dict(seq,groups=[],resume_source='/robot/path/no_longer_local',
        resume_source_relative='..',inherited_completed_records=kept)
    (sibling/'sequence.json').write_text(json.dumps(child))
    assert list(completed_records(sibling,synthetic=True))==['01_reference']
    child['inherited_completed_records']['01_reference']['raw_sha256']='invalid'
    (sibling/'sequence.json').write_text(json.dumps(child))
    with pytest.raises(ValueError,match='raw data changed'):completed_records(sibling,synthetic=True)


def test_resume_rejects_cycle_and_changed_hardware(tmp_path):
    folder=tmp_path/'01_reference';folder.mkdir();make_raw(folder,group7=False)
    seq=dict(format=PROFILE,joint='L1R1',plan_sha256=fingerprint(),synthetic=True,pid=0,boot_id='old-boot',
        groups=[dict(directory='01_reference',status='complete')])
    (tmp_path/'sequence.json').write_text(json.dumps(seq));cfg=contract();cfg['stiffness'][6]+=1
    with pytest.raises(ValueError,match='contract changed'):resume_controller(Controller('L1R1',cfg,-.9,.55),tmp_path,synthetic=True)
    seq.update(resume_source=str(tmp_path),resume_source_relative='.')
    (tmp_path/'sequence.json').write_text(json.dumps(seq))
    with pytest.raises(ValueError,match='Cyclic'):completed_records(tmp_path,synthetic=True)
