"""The publication boundary is tested without ROS or physical I/O."""
from types import SimpleNamespace
import numpy as np
import pytest
from coverage_campaign import Controller, ENVELOPES, contract, guard_profile, fingerprint
from highspeed import CommandDispatcher
from test_coverage_campaign import feedback


def running(candidate=.201, published=.199):
    c=Controller('L6',contract(),*ENVELOPES[6]['clearance'])
    c.state='running';c.started=0.;c.motion_start=0.;c.last_tick=.995
    c.limits['active_tracking_error_rad']=.2
    target=c.prepared.copy();target[c.j]=candidate
    c.steps[0]['wave']=SimpleNamespace(total=10.,target=lambda center,t:target.copy())
    d=CommandDispatcher(clock=lambda:1.001)
    d.last_target=c.prepared.copy();d.last_target[c.j]=published;d.last_time=.995
    return c,d,feedback(1.,c.prepared)


def test_rejected_candidate_stops_same_cycle_and_holds_only_published_target():
    c,d,latest=running();sent=[]
    events=d.tick(c,1.,latest,sent.append)
    assert c.state=='aborted' and c.reason=='candidate target rejected: active joint tracking error'
    rejection=next(e for e in events if e['kind']=='command_rejected')
    assert rejection['candidate_error_rad'][c.j]==pytest.approx(.201)
    assert rejection['published_error_rad'][c.j]==pytest.approx(.199)
    assert any(e['kind']=='aborted' for e in events)
    assert len(sent)==1 and sent[0][c.j]==pytest.approx(.199)
    assert c.target[c.j]==pytest.approx(.199) and d.last_target[c.j]==pytest.approx(.199)
    assert next(e for e in events if e['kind']=='command')['state']=='aborted'
    later=d.tick(c,1.005,feedback(1.005,c.prepared),sent.append)
    assert not any(e['kind'] in ('record_started','command_rejected') for e in later)
    assert all(q[c.j]==pytest.approx(.199) for q in sent)


def test_only_successful_publication_commits_and_timestamps_command():
    c,d,latest=running(candidate=.198);old=d.last_target.copy();seen=[]
    def send(q):
        np.testing.assert_array_equal(d.last_target,old)
        seen.append(q.copy())
    events=d.tick(c,1.,latest,send)
    assert c.state=='running' and d.last_target[c.j]==pytest.approx(.198)
    command=next(e for e in events if e['kind']=='command')
    assert command['t']==1.001 and command['control_t']==1.
    assert command['q']==seen[0].tolist()


def test_publication_exception_never_records_a_sent_command_or_retries_motion():
    c,d,latest=running(candidate=.198);calls=[]
    def fail(q):
        calls.append(q.copy());raise RuntimeError('synthetic transport failure')
    events=d.tick(c,1.,latest,fail)
    assert c.state=='aborted' and d.publication_failed
    assert not any(e['kind']=='command' for e in events)
    assert any(e['kind']=='publication_failed' for e in events)
    assert c.target[c.j]==pytest.approx(.199)
    d.tick(c,1.005,feedback(1.005,c.prepared),fail)
    assert len(calls)==1


@pytest.mark.parametrize('fault',['B','feedback_loss','competing','tracking','motor_disabled'])
def test_existing_stops_preserve_published_target_and_health_checks(fault):
    c,d,latest=running(candidate=.05,published=.05);sent=[]
    if fault=='B':latest['joy']['buttons'][1]=1
    if fault=='feedback_loss':latest['joint']['t']=0.
    if fault=='tracking':latest['joint']['q'][c.j]=-.16
    if fault=='motor_disabled':latest['health']['values'][c.j][1]=0
    events=d.tick(c,1.,latest,sent.append,unique=fault!='competing')
    assert c.state=='aborted' and any(e['kind']=='stop_snapshot' for e in events)
    assert c.target[c.j]==pytest.approx(.05)
    assert len(sent)==(1 if fault=='B' else 0)


def test_no_command_before_operator_preparation_or_when_first_candidate_rejected():
    c=Controller('L6',contract(),*ENVELOPES[6]['clearance']);d=CommandDispatcher();sent=[]
    for t in (0.,.005,.010):d.tick(c,t,feedback(t,c.prepared),sent.append)
    assert not sent and d.last_target is None
    # Reject after the waiting-state admission check, before the first publish.
    c.started=0.;c.released=True;buttons=[0]*15;buttons[6]=buttons[9]=1
    c.last_tick=2.995
    original=c.check
    c.check=lambda *args,**kw:'injected candidate fault' if not kw.get('joy',True) else original(*args,**kw)
    events=d.tick(c,3.,feedback(3.,c.prepared,buttons),sent.append)
    assert c.state=='aborted' and c.target is None and not sent
    assert any(e['kind']=='record_open' for e in events)
    assert any(e['kind']=='aborted' for e in events)


@pytest.mark.parametrize('joint',['L6','R6'])
def test_ankle_allowance_preserves_trajectory_slow_preparation_and_other_limits(joint):
    assert fingerprint()=='d4e20abb8e40d01da6faab9438228bc25364e7a8df20e67ce8b8fe9b67ca663f'
    c=Controller(joint,contract(),*ENVELOPES[6]['clearance'])
    high=next(s['wave'] for s in c.steps if s['name']=='04_speed_3')
    assert guard_profile(joint,high,True)['active_tracking_error_rad']==.25
    assert guard_profile(joint,c.steps[0]['wave'],True)['active_tracking_error_rad']==.12
    assert guard_profile(joint)['active_tracking_error_rad']==.12
    c.state='running';c.target=c.prepared.copy();c.limits=guard_profile(joint,high,True)
    latest=feedback(1.,c.prepared);latest['joint']['q'][c.j]=.249
    assert c.check(latest,1.) is None
    latest['joint']['q'][c.j]=.251
    assert c.check(latest,1.)=='active joint tracking error'
    latest=feedback(1.,c.prepared);latest['joint']['dq'][c.j]=7.51
    assert 'joint velocity' in c.check(latest,1.)
    latest=feedback(1.,c.prepared);latest['joint']['q'][c.j]=.341
    assert c.check(latest,1.)=='measured joint outside inspected window'


def test_full_L6_sequence_through_dispatcher_keeps_all_17_records():
    c=Controller('L6',contract(),*ENVELOPES[6]['clearance']);d=CommandDispatcher(clock=lambda:t)
    q=np.array(c.cfg['default_joint_pos']);ready=None;starts=[]
    def send(target):q[:]=target
    for k in range(40000):
        t=k*.02;buttons=[0]*15
        if 2.2<t<2.4:buttons[6]=buttons[9]=1
        if c.state=='ready' and ready is None:ready=t
        if ready is not None and .3<t-ready<.5:buttons[6]=1
        starts.extend(e for e in d.tick(c,t,feedback(t,q,buttons),send) if e['kind']=='record_started')
        if c.state in ('complete','aborted'):break
    assert c.state=='complete',c.reason
    assert len(c.completed)==len(starts)==17
    np.testing.assert_array_equal(d.last_target,c.prepared)


def test_initial_R4_recovery_is_bounded_and_only_for_L6_preparation():
    c=Controller('L6',contract(),*ENVELOPES[6]['clearance']);r4=9
    latest=feedback(1.,c.prepared);latest['joint']['q'][r4]=-.09
    assert c.check(latest,1.) is None
    latest['joint']['q'][r4]=-.101
    assert 'R4 outside model range' in c.check(latest,1.)
    latest['joint']['q'][r4]=-.09
    for state in ['ready','running','intermission','returning']:
        c.state=state;c.first_transition=True
        assert 'R4 outside model range' in c.check(latest,1.)
    c.state='settling';c.first_transition=False
    assert 'R4 outside model range' in c.check(latest,1.)
    other=Controller('R6',contract(),*ENVELOPES[6]['clearance'])
    assert 'R4 outside model range' in other.check(latest,1.)


def test_initial_R4_preparation_moves_monotonically_inward_from_feedback():
    c=Controller('L6',contract(),*ENVELOPES[6]['clearance']);d=CommandDispatcher(clock=lambda:t)
    q=c.prepared.copy();q[9]=-.09;sent=[]
    def send(target):sent.append(target[9]);q[:]=target
    for k in range(500):
        t=k*.02;buttons=[0]*15
        if 2.2<t<2.4:buttons[6]=buttons[9]=1
        d.tick(c,t,feedback(t,q,buttons),send)
        if c.state in ['ready','aborted']:break
    assert c.state=='ready',c.reason
    assert sent[0]==pytest.approx(-.09) and sent[-1]==pytest.approx(.2)
    assert np.all(np.diff(sent)>=-1e-12)
    assert max(np.diff(sent)/.02)<.12
