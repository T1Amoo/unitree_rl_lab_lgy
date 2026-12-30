"""PACE protocol/data regressions. No ROS nodes, hardware commands or simulator startup."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/w1196_pace'))
from protocol import Chirp, DT, Guards, NAMES, Preparation, contract, guard_reason, rotation_distance
from dataset import convert, check_dataset_use
from sequence import baseline7
from protocol import support_pose,support_selection,support_preparation
from replay_support import replay_inputs


def test_switch_support_restores_left_leg_and_raises_right_leg_in_four_seconds():
    cfg=contract();initial=support_pose(cfg,90);goal=support_pose(cfg,-90,joint='R2')
    np.testing.assert_array_equal(goal[:6],cfg['default_joint_pos'][:6])
    assert goal[7]==pytest.approx(-np.pi/2) and initial[1]==pytest.approx(np.pi/2)
    prep=support_preparation(-90);assert prep.duration(initial,goal)==4.
    q=np.array([prep.target(initial,goal,t) for t in np.arange(0,4+DT/2,DT)])
    np.testing.assert_allclose(q[0],initial);np.testing.assert_allclose(q[-1],goal,atol=1e-15)
    assert np.max(np.abs(np.diff(q,axis=0)/DT))<.65
    assert support_selection('L1','training',0,-90)==('R2',-90)


@pytest.mark.parametrize('args',[
    ('L1','training',90,-90),('R1','training',0,-90),('L1','training',90,0),
    ('L1','current',0,-90),('L1','training',0,90),
])
def test_support_rejects_conflicting_side_sign_or_preparation(args):
    with pytest.raises(ValueError):support_selection(*args)


@pytest.mark.parametrize('active,support,degrees',[('L1','R2',-90),('L2','R2',-90),('R4','L2',90)])
def test_replay_maps_only_opposite_support_joint_and_preserves_measured_data(active,support,degrees):
    cfg=contract();goal=support_pose(cfg,degrees,joint=support);index=NAMES.index(support)
    target=np.tile(goal,(10,1));target[:,NAMES.index(active)]+=np.linspace(0,.03,10)
    data={'active_joint':active,'joint_names':NAMES,'contract':cfg,
          'des_dof_pos':target.copy(),'dof_pos':target-.01,'dof_vel':np.full((10,12),.02),
          'support_pose_override':{'joint':support,'real_target_rad':float(goal[index]),'simulation_target_rad':0.}}
    original=deepcopy(data);mapped,q,dq=replay_inputs(data)
    keep=[i for i in range(12) if i!=index]
    np.testing.assert_array_equal(mapped[:,keep],target[:,keep])
    assert np.all(mapped[:,index]==0) and q[index]==0 and dq[index]==0
    for key in ('des_dof_pos','dof_pos','dof_vel'):np.testing.assert_array_equal(data[key],original[key])
    data['support_pose_override']['real_target_rad']*=-1
    with pytest.raises(ValueError):replay_inputs(data)


def test_seven_group_plan_fits_one_common_window_and_retains_independent_holdout():
    cfg=contract()
    for joint in NAMES:
        plan=baseline7(joint);assert len(plan)==7 and len({n for n,_,_ in plan})==7
        assert sum(s.total for _,_,s in plan)==178.
        center=cfg['default_joint_pos'][NAMES.index(joint)]
        for _,_,s in plan:
            assert s.joint==joint and s.peak_speed()<.8
            s.check_window(cfg['default_joint_pos'],center-.06,center+.06)
        assert plan[1][2]==plan[2][2]
        assert plan[-1][1]=='holdout' and plan[-1][2] not in [s for _,_,s in plan[:-1]]


def test_fast_sequence_cannot_be_enabled_on_hardware_topics(tmp_path):
    import subprocess
    folder=tmp_path/'must_not_exist'
    result=subprocess.run([sys.executable,str(ROOT/'tools/w1196_pace/collect.py'),
        '--execute','--sequence','baseline7','--fast-mock-sequence','--output',str(folder)],capture_output=True,text=True)
    assert result.returncode==2 and 'requires --mock' in result.stderr
    assert not folder.exists()


@pytest.mark.parametrize('joint',['L2','R2'])
def test_hip_frequency_comparison_uses_screened_common_amplitude_without_changing_ankles(joint):
    r2=baseline7(joint)
    assert [s.amplitude for _,_,s in r2[3:6]]==[.025]*3
    assert [s.f0 for _,_,s in r2[3:6]]==[2.,3.,4.]
    assert all('A0025' in n for n,_,_ in r2[3:6])
    assert [s.amplitude for _,_,s in r2[:3]]==[.03,.05,.05]
    for joint in ('R1','R5','R6'):
        assert [s.amplitude for _,_,s in baseline7(joint)[3:6]]==[.03]*3


def healthy(now=10.):
    return {
        'joint': {'t': now, 'q': [0.]*12, 'dq': [0.]*12},
        'health': {'t': now, 'values': np.tile([.001,1.,30.,25.], (12,1)).tolist()},
        'imu': {'t': now, 'quaternion': [1.,0.,0.,0.], 'omega': [0.,0.,0.]},
        'joy': {'t': now},
    }


def fixture_recording(folder, change=None):
    """A complete four-second trial with asynchronous 100Hz commands / 200Hz feedback."""
    spec = Chirp(joint='L3', duration=2., before=1., after=1., taper=.5, f0=.5, f1=2.)
    start, end = 10., 14.
    center = np.linspace(-.1, .1, 12)
    manifest = {'format_version':1, 'status':'complete', 'motion_start':start, 'motion_end':end,
                'contract':{'joint_names':NAMES, 'dt':DT}, 'chirp':asdict(spec),
                'base_quaternion':[1.,0.,0.,0.], 'center':center.tolist(), 'synthetic':True}
    events = []
    for k in range(-50, 851):
        t = start+k*DT
        q = center.copy()
        # A linear feedback function permits an exact independent interpolation oracle.
        q[2] += .002*(t-start)
        events.append({'kind':'joint','t':t,'names':NAMES,'q':q.tolist(),
                       'dq':[0.,0.,.002]+[0.]*9})
        events.append({'kind':'health','t':t,'values':np.tile([.001,1.,30.,25.],(12,1)).tolist()})
        if k%2==0:
            events.append({'kind':'imu','t':t,'quaternion':[1.,0.,0.,0.],'omega':[0.,0.,0.]})
            events.append({'kind':'command','t':t,'q':spec.target(center,t-start).tolist()})
    if change:change(manifest,events)
    folder.mkdir()
    (folder/'manifest.json').write_text(json.dumps(manifest))
    (folder/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    return manifest,events


def test_contract_distinguishes_policy_pose_order_from_sdk_gain_order():
    cfg = contract()
    assert cfg['joint_names']==NAMES
    np.testing.assert_allclose(cfg['default_joint_pos'],[-.1,0.,0.,.2,-.1,0.]*2)
    np.testing.assert_array_equal(cfg['stiffness'],[300.]*5+[50.]+[300.]*5+[50.])
    np.testing.assert_array_equal(cfg['damping'],[5.]*5+[1.]+[5.]*5+[1.])
    assert cfg['encoder_bias']==[0.]*12
    assert cfg['dt']==.005


def test_default_preparation_starts_without_jump_and_respects_speed_for_large_pose_change():
    prep=Preparation();goal=np.asarray(contract()['default_joint_pos'])
    initial=goal.copy();initial[4]=.482;initial[6]=-.1467
    duration=prep.duration(initial,goal)
    assert 4.5<duration<4.6
    original=Preparation(max_target_speed=.04,minimum_duration=5.)
    assert duration*5==pytest.approx(original.duration(initial,goal))
    t=np.arange(0,duration+DT,DT)
    targets=np.stack([prep.target(initial,goal,x) for x in t])
    np.testing.assert_allclose(targets[0],initial,atol=1e-15)
    np.testing.assert_allclose(targets[-1],goal,atol=1e-15)
    assert np.max(np.abs(np.diff(targets,axis=0)/DT))<=.2+1e-10
    assert np.all(targets>=np.minimum(initial,goal)-1e-12)
    assert np.all(targets<=np.maximum(initial,goal)+1e-12)
    assert np.max(np.abs(targets[1]-targets[0]))<1e-5
    assert prep.duration(goal,goal)*5==original.duration(goal,goal)


@pytest.mark.parametrize('fault',['position','velocity'])
def test_settling_requires_measured_joint_position_and_velocity(fault):
    prep=Preparation();latest=healthy();goal=np.zeros(12)
    assert prep.settled(latest,goal)
    if fault=='position':latest['joint']['q'][9]=.031
    else:latest['joint']['dq'][9]=.051
    assert not prep.settled(latest,goal)


def test_base_angular_speed_does_not_prevent_joint_settling():
    latest=healthy();latest['imu']['omega']=[1.2,0.,0.]
    assert Preparation().settled(latest,np.zeros(12))


def test_converter_excludes_preparation_commands_from_fitting(tmp_path):
    def change(manifest,events):
        for e in events:
            if e['kind']=='command' and e['t']<manifest['motion_start']:
                e['q']=[x+.4 for x in e['q']];e['state']='positioning'
    folder=tmp_path/'preparation';manifest,_=fixture_recording(folder,change)
    result=convert(folder)
    others=[i for i in range(12) if i!=2]
    np.testing.assert_allclose(result['des_dof_pos'][:,others],
                               np.tile(np.asarray(manifest['center'])[others],(800,1)))


@pytest.mark.parametrize('joint', NAMES)
def test_chirp_only_moves_selected_joint_and_returns_to_center(joint):
    spec = Chirp(joint=joint)
    center = np.linspace(-.1,.2,12)
    t = np.arange(0.,spec.total+DT,DT)
    targets = np.stack([spec.target(center,v) for v in t])
    selected=NAMES.index(joint)
    other=[i for i in range(12) if i!=selected]
    np.testing.assert_allclose(targets[:,other],np.tile(center[other],(len(t),1)),rtol=0,atol=0)
    assert np.max(np.abs(targets[:,selected]-center[selected])) <= spec.amplitude+1e-12
    np.testing.assert_allclose(targets[t<=spec.before],np.tile(center,((t<=spec.before).sum(),1)),atol=1e-12)
    np.testing.assert_allclose(targets[t>=spec.before+spec.duration],np.tile(center,((t>=spec.before+spec.duration).sum(),1)),atol=1e-12)
    assert spec.peak_speed()<=.8


@pytest.mark.parametrize('kwargs',[
    {'amplitude':0.}, {'amplitude':float('nan')}, {'f0':0.}, {'f1':6.},
    {'duration':1.}, {'taper':0.}, {'joint':'L7'}, {'amplitude':.15,'f1':5.},
])
def test_invalid_or_excessive_trajectory_is_rejected(kwargs):
    with pytest.raises(ValueError):Chirp(**kwargs)


def test_clearance_is_absolute_joint_space_and_includes_full_amplitude():
    spec=Chirp(joint='R6',amplitude=.03)
    center=np.zeros(12);center[-1]=.2
    spec.check_window(center,.16,.24)
    for lower,upper in [(0.,.21),(.19,.5),(.3,.1),(-np.inf,np.inf)]:
        with pytest.raises(ValueError):spec.check_window(center,lower,upper)


@pytest.mark.parametrize('fault',[
    'missing_joint','stale_joint','future_imu','stale_joy','motor_disabled','motor_fault',
    'motor_age','negative_motor_age','mos_hot','rotor_hot','velocity','nonfinite_gyro',
    'tracking','nonfinite_joint','invalid_quaternion','malformed_health',
])
def test_each_runtime_guard_rejects_invalid_trial(fault):
    latest=healthy();target=np.zeros(12)
    if fault=='missing_joint':del latest['joint']
    elif fault=='stale_joint':latest['joint']['t']-=.101
    elif fault=='future_imu':latest['imu']['t']+=.001
    elif fault=='stale_joy':latest['joy']['t']-=.401
    elif fault=='motor_disabled':latest['health']['values'][7][1]=0
    elif fault=='motor_fault':latest['health']['values'][7][1]=10
    elif fault=='motor_age':latest['health']['values'][7][0]=.101
    elif fault=='negative_motor_age':latest['health']['values'][7][0]=-.001
    elif fault=='mos_hot':latest['health']['values'][7][2]=65
    elif fault=='rotor_hot':latest['health']['values'][7][3]=60
    elif fault=='velocity':latest['joint']['dq'][7]=1.51
    elif fault=='nonfinite_gyro':latest['imu']['omega'][1]=np.nan
    elif fault=='tracking':latest['joint']['q'][7]=.121
    elif fault=='nonfinite_joint':latest['joint']['q'][7]=np.nan
    elif fault=='invalid_quaternion':latest['imu']['quaternion']=[0.,0.,0.,0.]
    else:latest['health']['values']=[[0.]*4]*11
    assert guard_reason(latest,10.,target) is not None


@pytest.mark.parametrize('axis',[1,2,3])
def test_valid_base_motion_is_record_only_and_invalid_imu_still_rejected(axis):
    latest=healthy();q=[np.cos(.6),0.,0.,0.];q[axis]=np.sin(.6)
    latest['imu']['quaternion']=q
    assert guard_reason(latest,10.,np.zeros(12)) is None
    latest['imu']['omega'][axis-1]=1.2
    assert guard_reason(latest,10.,np.zeros(12)) is None
    latest['imu']['omega'][axis-1]=np.nan
    assert guard_reason(latest,10.,np.zeros(12))=='invalid IMU angular velocity'


def test_hold_can_outlive_joy_but_never_bad_motor_feedback():
    latest=healthy();latest['joy']['t']-=1
    assert guard_reason(latest,10.)=='stale joy'
    assert guard_reason(latest,10.,require_joy=False) is None
    latest['health']['values'][0][1]=0
    assert guard_reason(latest,10.,require_joy=False) is not None


def test_quaternion_sign_change_is_not_body_rotation():
    assert rotation_distance([1.,0.,0.,0.],[-1.,0.,0.,0.])==0.


def test_converter_uses_200hz_and_command_hold_without_fake_phase_shift(tmp_path):
    folder=tmp_path/'trial';manifest,events=fixture_recording(folder)
    result=convert(folder);grid=manifest['motion_start']+result['time']
    commands=[e for e in events if e['kind']=='command']
    expected=[]
    for t in grid:
        expected.append(next(e['q'] for e in reversed(commands) if e['t']<=t))
    np.testing.assert_array_equal(result['des_dof_pos'],expected)
    center=manifest['center']
    np.testing.assert_allclose(result['dof_pos'][:,2],center[2]+.002*result['time'],atol=1e-12)
    np.testing.assert_allclose(np.diff(result['time']),DT,atol=1e-14)
    assert result['dof_pos'].shape==(800,12)
    assert result['active_joint']=='L3' and result['source']=='mock_interface'


@pytest.mark.parametrize('fault',[
    'incomplete','wrong_order','joint_gap','command_gap','duplicate_time','missing_coverage',
    'joint_nan','disabled_motor','gyro','rotation','moving_other_target',
])
def test_converter_rejects_invalid_recording_instead_of_filling_or_shifting(tmp_path,fault):
    def change(manifest,events):
        if fault=='incomplete':manifest['status']='aborted'
        elif fault=='wrong_order':
            for e in events:
                if e['kind']=='joint':e['names']=NAMES[::-1]
        elif fault in ('joint_gap','command_gap'):
            kind=fault.removesuffix('_gap')
            events[:]=[e for e in events if not (e['kind']==kind and 11.<e['t']<11.05)]
        elif fault=='duplicate_time':
            selected=[e for e in events if e['kind']=='joint'];selected[1]['t']=selected[0]['t']
        elif fault=='missing_coverage':events[:]=[e for e in events if e['kind']!='command' or e['t']>10.1]
        else:
            event=next(e for e in events if e['kind']=={
                'joint_nan':'joint','disabled_motor':'health','gyro':'imu',
                'rotation':'imu','moving_other_target':'command'}[fault] and e['t']>11.)
            if fault=='joint_nan':event['q'][0]=np.nan
            elif fault=='disabled_motor':event['values'][0][1]=0
            elif fault=='gyro':event['omega'][0]=.251
            elif fault=='rotation':event['quaternion']=[np.cos(.061),np.sin(.061),0.,0.]
            else:event['q'][9]+=.02
    folder=tmp_path/'bad';fixture_recording(folder,change)
    with pytest.raises(ValueError):convert(folder)
    if fault not in ('gyro','rotation'):
        with pytest.raises(ValueError):convert(folder,allow_base_motion=True)


@pytest.mark.parametrize('role,use',[('fit','fit'),('repeatability','fit'),('holdout','validation')])
def test_exploratory_motion_keeps_raw_data_quality_flags_and_validation_split(tmp_path,role,use):
    folder=tmp_path/'moving'
    def change(manifest,events):
        manifest['sequence']={'index':7 if role=='holdout' else 5,'count':7,'role':role}
        for e in events:
            if e['kind']=='imu':
                e['omega']=[.4,0.,0.];e['quaternion']=[np.cos(.1),np.sin(.1),0.,0.]
    fixture_recording(folder,change)
    raw={f.name:f.read_bytes() for f in folder.iterdir()}
    with pytest.raises(ValueError,match='Base moved'):convert(folder)
    data=convert(folder,allow_base_motion=True)
    assert data['dataset_use']==use and data['sequence']['role']==role
    quality=data['quality']
    assert quality['accepted'] and not quality['fixed_base_accepted']
    assert quality['base_motion_override_applied'] and quality['warnings']
    assert quality['max_base_rotation_rad']==pytest.approx(.2)
    assert quality['max_base_gyro_rad_s']==pytest.approx(.4)
    assert raw=={f.name:f.read_bytes() for f in folder.iterdir()}
    if role=='holdout':
        check_dataset_use(data,'validate')
        with pytest.raises(ValueError,match='reserved for validation'):check_dataset_use(data,'fit')
        with pytest.raises(ValueError,match='reserved for validation'):
            check_dataset_use(data,'fit',allow_training_replay=True)
    else:
        check_dataset_use(data,'fit')
        with pytest.raises(ValueError,match='held-out group 7'):check_dataset_use(data,'validate')
        check_dataset_use(data,'validate',allow_training_replay=True)
    baseline=tmp_path/'still';fixture_recording(baseline)
    expected=convert(baseline)
    for key in ('time','des_dof_pos','dof_pos','dof_vel'):
        np.testing.assert_array_equal(data[key],expected[key])


def test_operator_positioning_before_arm_does_not_contaminate_valid_trial(tmp_path):
    def change(manifest,events):
        for e in events:
            if e['t']<manifest['motion_start'] or e['t']>manifest['motion_end']:
                if e['kind']=='imu':
                    e['omega']=[.8,0.,0.];e['quaternion']=[np.cos(.25),np.sin(.25),0.,0.]
                if e['kind']=='health':e['values'][0][1]=0
    folder=tmp_path/'positioning';fixture_recording(folder,change)
    result=convert(folder)
    assert result['quality']['max_base_gyro_rad_s']==0.
    assert result['quality']['max_base_rotation_rad']==0.


@pytest.mark.parametrize('fault',[
    'no_excitation','weak_excitation','outside_chirp_amplitude','other_joint_wrong_hold',
    'short_recording','long_recording','nan_center','wrong_center_shape','wrong_dt','unknown_format',
])
def test_converter_requires_complete_excitation_and_trustworthy_metadata(tmp_path,fault):
    def change(manifest,events):
        selected=NAMES.index(manifest['chirp']['joint'])
        center=manifest['center'][selected]
        if fault=='short_recording':manifest['motion_end']-=.03
        elif fault=='long_recording':manifest['motion_end']+=.03
        elif fault=='nan_center':manifest['center'][selected]=np.nan
        elif fault=='wrong_center_shape':manifest['center']=manifest['center'][:11]
        elif fault=='wrong_dt':manifest['contract']['dt']=.0025
        elif fault=='unknown_format':manifest['format_version']=2
        else:
            for e in events:
                if e['kind']!='command':continue
                if fault=='no_excitation':e['q'][selected]=center
                elif fault=='weak_excitation':e['q'][selected]=center+.5*(e['q'][selected]-center)
                elif fault=='outside_chirp_amplitude':e['q'][selected]=center+2*(e['q'][selected]-center)
                elif fault=='other_joint_wrong_hold':e['q'][9]+=.02
    folder=tmp_path/'bad-excitation';fixture_recording(folder,change)
    with pytest.raises(ValueError):convert(folder)
    with pytest.raises(ValueError):convert(folder,allow_base_motion=True)


@pytest.mark.parametrize('boundary',['start','end'])
def test_converter_checks_the_actual_interpolation_brackets_at_trial_boundaries(tmp_path,boundary):
    def change(manifest,events):
        start,end=manifest['motion_start'],manifest['motion_end']
        left,right=(start-.075,start+.02) if boundary=='start' else (end-.02,end+.075)
        events[:]=[e for e in events if not(e['kind']=='joint' and left<e['t']<right)]
    folder=tmp_path/'boundary-gap';fixture_recording(folder,change)
    with pytest.raises(ValueError,match='gap'):convert(folder)


def test_offline_preflight_never_imports_ros_or_opens_a_control_node(monkeypatch,capsys):
    import builtins
    original=builtins.__import__
    def forbidden(name,*args,**kwargs):
        if name=='rclpy' or name.startswith('sensor_msgs') or name.startswith('std_msgs'):
            raise AssertionError('Offline preflight attempted ROS import: '+name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',forbidden)
    monkeypatch.setattr(sys,'argv',['collect.py','--check-only'])
    runpy.run_path(str(ROOT/'tools/w1196_pace/collect.py'),run_name='__main__')
    report=json.loads(capsys.readouterr().out)
    assert report['mode']=='offline; no ROS node or hardware'


def test_event_log_drains_all_records_and_refuses_to_overwrite(tmp_path):
    from collect import EventLog
    path=tmp_path/'events.jsonl';log=EventLog(path)
    expected=[{'kind':'sample','t':i*.005,'q':[float(i)]*12} for i in range(100)]
    for event in expected:log.put(deepcopy(event))
    log.close()
    assert [json.loads(line) for line in path.read_text().splitlines()]==expected
    with pytest.raises(FileExistsError):EventLog(path)


def test_event_log_reports_serialization_failure_instead_of_claiming_saved(tmp_path):
    from collect import EventLog
    log=EventLog(tmp_path/'bad.jsonl');log.put({'q':float('nan')})
    with pytest.raises(RuntimeError,match='Log not saved'):log.close()
