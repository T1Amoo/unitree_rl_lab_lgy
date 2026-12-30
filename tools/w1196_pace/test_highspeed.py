"""Virtual-clock full-plan state transitions and stop behavior, without ROS."""
import json
from pathlib import Path
import numpy as np
from highspeed import Controller,Wave,joint_limits,guard_profile
from protocol import contract,NAMES,Chirp


def run(joint,case):
    cfg=contract();c=Controller(joint,cfg,*((.1,1.15) if joint.endswith('4') else (-.25,.25)))
    q=np.array(cfg['default_joint_pos']);ready=None;started=False;commands=[];events=[];fault=False
    for k in range(200000):
        t=k*.005;buttons=[0]*15
        if 2.1<t<2.3:buttons[6]=1
        if 3<t<3.2:buttons[6]=buttons[9]=1
        if c.state=='ready' and ready is None:ready=t
        if ready is not None and .2<t-ready<.4:buttons[6]=1;started=True
        if c.target is not None:q=c.target.copy();commands.append((t,q.copy()))
        latest=dict(joint=dict(t=t,q=q.tolist(),dq=[0.]*12),imu=dict(t=t,quaternion=[1.,0.,0.,0.],omega=[.9,0.,0.]),
                    health=dict(t=t,values=[[.001,1.,30.,25.]]*12),joy=dict(t=t,buttons=buttons,axes=[0.]*6))
        trigger=(c.index==2 and c.state=='running')
        unique=True
        if case!='normal' and trigger:
            fault=True
            if case=='B':buttons[1]=1
            elif case=='joy_loss':latest['joy']['t']=t-.5
            elif case=='feedback_loss':latest['joint']['t']=t-.2
            elif case=='motor_fault':latest['health']['values'][0][1]=0
            elif case=='competing':unique=False
            elif case=='other_speed':latest['joint']['dq'][(c.j+1)%12]=2.
            elif case=='position':latest['joint']['q'][c.j]=c.upper+.01
        events+=c.tick(t,latest,unique=unique)
        if c.state in ('aborted','complete'):break
    assert started and commands[0][0]>=3
    if case=='normal':
        assert c.state=='complete',(c.state,c.reason)
        assert len(c.completed)==len(c.steps)
        np.testing.assert_allclose(c.target,c.prepared)
        starts=[e for e in events if e['kind']=='record_started'];ends=[e for e in events if e['kind']=='record_complete']
        for step,s,e in zip(c.steps,starts,ends):
            assert abs(e['t']-s['t']-step['wave'].total)<.006
            assert s['center'][c.j]==step['center_rad']
            assert step['role']=='holdout' if step['group']==7 else step['role']!='holdout'
        for s,e in zip(starts[1:],ends[:-1]):assert s['t']-e['t']>=11.-.01
        assert c.steps[-4 if joint.endswith('4') else -3]['selected_reference']=='04_speed_5' if joint.endswith('4') else True
    else:
        assert fault and c.state=='aborted' and len(c.completed)==2,(case,c.state,c.reason,c.completed)
        previous=c.target.copy();c.tick(t+.005,latest);np.testing.assert_array_equal(c.target,previous)
    return dict(joint=joint,case=case,status=c.state,reason=c.reason,completed=len(c.completed),virtual_seconds=t)


def preparation_case(invalid, ankle_droop=False):
    cfg=contract();c=Controller('L4',cfg,.1,1.15)
    q=np.array([-2.7,0,.18,1.9,-.67,.08,-2.7,-.47,-.16,1.89,-.65,-.14])
    if invalid:q[0]=3.4365224838256836
    if ankle_droop:q[11]=-.4285879135131836
    initial=q.copy()
    events=[];commands=[];previous=q.copy()
    for k in range(2200):
        t=k*.005;buttons=[0]*15
        if 3<t<3.2:buttons[6]=buttons[9]=1
        if c.target is not None:q=c.target.copy();commands.append(q.copy())
        dq=(q-previous)/.005;previous=q.copy()
        latest=dict(joint=dict(t=t,q=q.tolist(),dq=dq.tolist()),imu=dict(t=t,quaternion=[1.,0.,0.,0.],omega=[0.]*3),
                    health=dict(t=t,values=[[.001,1.,30.,25.]]*12),joy=dict(t=t,buttons=buttons,axes=[0.]*6))
        events+=c.tick(t,latest)
    if invalid:
        assert c.state=='waiting' and c.target is None and not commands
        assert any(e['kind']=='refused' and 'L1 outside model range' in e['reason'] for e in events)
    else:
        assert c.state=='ready' and not c.completed,(c.state,c.reason)
        assert not any(e['kind']=='record_started' for e in events)
        np.testing.assert_allclose(c.target,c.prepared)
        assert np.max(abs(np.diff(np.array(commands),axis=0))/.005)<1.5
        limits=joint_limits();lower=np.minimum(limits[:,0],initial);upper=np.maximum(limits[:,1],initial)
        assert np.all(np.array(commands)>=lower) and np.all(np.array(commands)<=upper)
        if ankle_droop:
            assert np.all(np.diff(np.array(commands)[:,11])>=-1e-12)
            latest['joint']['q'][11]=-.4285879135131836
            assert 'R6 outside model range' in c.check(latest,t) # Already ready: standard model bounds.
            latest['joint']['q'][11]=0.
        c.state='running';latest['joint']['q'][3]=1.9
        assert c.check(latest,t)=='measured joint outside inspected window'
    return dict(case='out_of_range_hip_rejected' if invalid else 'ankle_inward_initial_recovery' if ankle_droop else 'folded_knee_button_return',passed=True)


def velocity_phase_limits():
    cfg=contract();c=Controller('L4',cfg,.1,1.15)
    latest=dict(joint=dict(t=0.,q=c.prepared.tolist(),dq=[0.]*12),imu=dict(t=0.,quaternion=[1.,0.,0.,0.],omega=[0.]*3),
                health=dict(t=0.,values=[[.001,1.,30.,25.]]*12),joy=dict(t=0.,buttons=[0]*15,axes=[0.]*6))
    for j in [NAMES.index('L4'),NAMES.index('R6')]:
        for v in [1.5274734497070312,2.999,3.]:
            latest['joint']['dq'][j]=v;assert c.check(latest,0.) is None
        latest['joint']['dq'][j]=3.001;assert 'velocity' in c.check(latest,0.)
        latest['joint']['dq'][j]=0.
    c.state='running';w=next(s['wave'] for s in c.steps if s['name']=='04_speed_5');c.limits=guard_profile('L4',w,True)
    assert c.limits['active_velocity_rad_s']==6 and c.limits['other_velocity_rad_s']==1.5
    latest['joint']['dq'][3]=5.;assert c.check(latest,0.) is None
    latest['joint']['dq'][11]=1.5274734497070312;assert c.check(latest,0.)=='non-test joint velocity'
    latest['joint']['dq'][11]=0.;latest['joint']['dq'][3]=6.001;assert 'velocity' in c.check(latest,0.)
    assert c.transition_seconds==4.
    c.state='waiting';latest['joint']['dq']=[0.]*12;latest['joint']['q'][11]=-.451
    assert 'R6 outside model range' in c.check(latest,0.)
    return dict(case='return_3_rad_s_sweep_limits_unchanged',passed=True)


if __name__=='__main__':
    output=Path('reports/w1196_pace_retest_20261106/preparation/controller_tests.json')
    results=[run(j,'normal') for j in ['L4','L6','R4','R6']]
    results += [run('L4',c) for c in ['B','joy_loss','feedback_loss','motor_fault','competing','other_speed','position']]
    results += [preparation_case(False),preparation_case(True)]
    results += [preparation_case(False,ankle_droop=True)]
    results += [velocity_phase_limits()]
    try:Chirp(joint='L4',amplitude=.3,f0=2,f1=2)
    except ValueError:pass
    else:raise AssertionError('Old profile must remain unchanged')
    output.write_text(json.dumps(dict(passed=True,hardware_io=False,cases=results),indent=2)+'\n')
    print(output)
