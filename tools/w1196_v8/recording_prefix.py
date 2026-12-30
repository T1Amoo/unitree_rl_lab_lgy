"""Validate an uninterrupted prefix of an aborted recording without changing RAW status."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
from protocol import DT, NAMES, Chirp, rotation_distance, write_json, support_override_index


def convert_prefix(folder, end_seconds, *, allow_base_motion=False):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest.get('format_version')!=1 or manifest.get('contract',{}).get('dt')!=DT:
        raise ValueError('Unsupported recording version or sample interval; expected version 1 / 200 Hz')
    if manifest.get('status') != 'aborted' or manifest.get('reason')!='stale health':
        raise ValueError('Prefix recovery is only for the reviewed stale-health interruption')
    if manifest.get('sequence',{}).get('role') not in ('fit','repeatability'):
        raise ValueError('Never repurpose a holdout recording as fitting data')
    if manifest['contract']['joint_names'] != NAMES:
        raise ValueError('Unexpected joint order')
    streams = {k:[] for k in ('joint','command','imu','health')}
    for line in (folder/'events.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event.get('kind') in streams:streams[event['kind']].append(event)
    start = manifest['motion_start']
    if not 2 <= end_seconds < manifest['motion_end']-start-.1:
        raise ValueError('Prefix must end before the interruption')
    end = start+end_seconds
    paired=manifest.get('profile')=='w1196_paired_hips_v1'
    if paired:
        from paired_hips import Wave
        spec=Wave(**manifest['chirp'])
        if manifest.get('active_joints')!=['L1','R1'] or not manifest.get('coupled_excitation'):
            raise ValueError('Paired metadata missing or inconsistent')
    elif manifest.get('profile')=='w1196_coverage_v8_v1':
        from coverage_campaign import Wave
        spec=Wave(**manifest['chirp'])
    elif manifest.get('profile')=='w1196_highspeed_retest_v1':
        from highspeed import Wave
        spec=Wave(**manifest['chirp'])
    else:spec=Chirp(**manifest['chirp'])
    if end_seconds>spec.total:raise ValueError('Prefix exceeds the planned trajectory')
    grid = start+np.arange(int(np.floor((end-start)/DT)))*DT
    if len(grid) < 200:raise ValueError('Less than one second of data')
    report = {'joint_names':NAMES,'dt':DT,'samples':len(grid),
              'time_basis':'host monotonic receipt; no cross-correlation shift; command is zero-order held',
              'raw_sha256':hashlib.sha256((folder/'events.jsonl').read_bytes()).hexdigest()}
    times = {}
    for kind, events in streams.items():
        t = np.asarray([e['t'] for e in events],float)
        if len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError(f'{kind}: missing or nonmonotonic timestamps')
        if t[0]>grid[0] or t[-1]<grid[-1]:raise ValueError(f'{kind}: missing coverage; extrapolation forbidden')
        # Include the actual bracketing samples used by interpolation/ZOH.
        # A fixed padding can hide a gap whose far endpoint lies outside it.
        lo=max(0,int(np.searchsorted(t,grid[0],side='right'))-1)
        hi=min(len(t)-1,int(np.searchsorted(t,grid[-1],side='left')))
        max_gap=float(np.max(np.diff(t[lo:hi+1])))
        report[kind+'_max_gap_s']=max_gap
        if max_gap>(.05 if kind=='imu' else .025):raise ValueError(f'{kind}: data gap {max_gap:.5f}s')
        times[kind]=t
    commands=np.asarray([e['q'] for e in streams['command']],float)
    q=np.asarray([e['q'] for e in streams['joint']],float)
    dq=np.asarray([e['dq'] for e in streams['joint']],float)
    if any(x.shape!=(len(streams[k]),12) or not np.isfinite(x).all()
           for k,x in [('command',commands),('joint',q),('joint',dq)]):
        raise ValueError('Invalid command or joint data')
    for e in streams['joint']:
        if e.get('names')!=NAMES:raise ValueError('Joint names changed')
    desired=commands[np.searchsorted(times['command'],grid,side='right')-1]
    measured=np.column_stack([np.interp(grid,times['joint'],q[:,i]) for i in range(12)])
    velocity=np.column_stack([np.interp(grid,times['joint'],dq[:,i]) for i in range(12)])
    h=np.asarray([e['values'] for e in streams['health'] if start<=e['t']<=end],float).reshape(-1,12,4)
    if not np.isfinite(h).all() or np.any(h[:,:,1]!=1) or np.max(h[:,:,0])>.1 or np.min(h[:,:,0])<0:
        raise ValueError('Bad motor health in recording')
    ref=manifest['base_quaternion']
    imu_window=[e for e in streams['imu'] if start<=e['t']<=end]
    angles=[rotation_distance(e['quaternion'],ref) for e in imu_window]
    omega=np.asarray([e['omega'] for e in imu_window],float)
    if omega.shape!=(len(angles),3) or not np.isfinite(omega).all():raise ValueError('Invalid IMU')
    report['max_base_rotation_rad']=float(max(angles))
    report['max_base_gyro_rad_s']=float(np.max(np.linalg.norm(omega,axis=1)))
    # Offline approximation screening only; runtime IMU magnitude guards are disabled.
    fixed_base_ok=max(angles)<=.12 and report['max_base_gyro_rad_s']<=.25
    report.update(fixed_base_accepted=fixed_base_ok,
                  base_motion_thresholds={'rotation_rad':.12,'gyro_rad_s':.25},
                  base_motion_override_requested=bool(allow_base_motion),
                  base_motion_override_applied=bool(allow_base_motion and not fixed_base_ok),
                  admission='fixed_base_screen' if fixed_base_ok else 'exploratory_moving_base',
                  warnings=[] if fixed_base_ok else [
                      'Base motion exceeds fixed-base screening thresholds; exploratory results may include support/body dynamics.'])
    if not fixed_base_ok and not allow_base_motion:
        raise ValueError('Base moved too much for the fixed-base identification approximation')
    active=NAMES.index(manifest['chirp']['joint'])
    active_ids=[NAMES.index(n) for n in manifest['active_joints']] if paired else [active]
    other=[i for i in range(12) if i not in active_ids]
    if np.max(np.ptp(desired[:,other],axis=0))>1e-5:raise ValueError('Non-test joints were commanded to move')
    center=np.asarray(manifest['center'],float)
    if center.shape!=(12,) or not np.isfinite(center).all():raise ValueError('Invalid captured center')
    if np.max(np.abs(desired[:,other]-center[other]))>1e-5:
        raise ValueError('Non-test joint targets differ from captured center')
    if np.max(np.abs(desired[:,active_ids]-center[active_ids]))>spec.amplitude+1e-4:
        raise ValueError('Recorded command exceeds proposed amplitude')
    planned_span=float(np.ptp(spec.offset(grid-start)))
    if planned_span<1e-4 or np.any(np.ptp(desired[:,active_ids],axis=0)<.8*planned_span):
        raise ValueError('Insufficient command excitation; a stationary recording cannot identify dynamics')
    if paired:
        if abs(center[0]+center[6]+.2)>1e-8 or np.max(abs(desired[:,0]+desired[:,6]+.2))>1e-5:
            raise ValueError('Paired targets are not opposite around the default hip posture')
        if manifest.get('support_pose_override'):raise ValueError('Paired test must not fold the contralateral leg')
    report['max_tracking_error_rad']=float(np.max(np.abs(desired-measured)))
    report['active_joints']=[NAMES[i] for i in active_ids]
    if not paired:report['active_joint']=NAMES[active]
    report['motor_max_mos_c']=float(np.max(h[:,:,2]));report['motor_max_rotor_c']=float(np.max(h[:,:,3]))
    report['accepted']=True
    data={'time':np.arange(len(grid))*DT,'dof_pos':measured,'des_dof_pos':desired,'dof_vel':velocity,
          'joint_names':NAMES,'base_quaternion':ref,
          'contract':manifest['contract'],'quality':report,'source':'real_robot' if not manifest.get('synthetic') else 'mock_interface'}
    if paired:data.update(active_joints=['L1','R1'],coupled_excitation=True,fit_requires_coupled_replay=True,
                          target_rule=manifest['target_rule'],experiment_condition=manifest['experiment_condition'])
    else:data['active_joint']=NAMES[active]
    all_omega=np.asarray([e['omega'] for e in streams['imu']],float)
    data['imu_omega']=np.column_stack([np.interp(grid,times['imu'],all_omega[:,i]) for i in range(3)])
    if all('acceleration_raw' in e for e in streams['imu']):
        acceleration=np.asarray([e['acceleration_raw'] for e in streams['imu']],float)
        if acceleration.shape==(len(streams['imu']),3) and np.isfinite(acceleration).all():
            data['imu_acceleration_raw']=np.column_stack([np.interp(grid,times['imu'],acceleration[:,i]) for i in range(3)])
    if manifest.get('sequence'):
        data['sequence']=manifest['sequence']
        role=data['sequence']['role']
        if role not in ('fit','repeatability','holdout'):
            raise ValueError('Unknown recording sequence role')
        data['dataset_use']='validation' if role=='holdout' else 'fit'
    if manifest.get('support_pose_override'):
        override=manifest['support_pose_override']
        support_id=support_override_index(NAMES[active],override,NAMES,manifest['contract']['default_joint_pos'])
        if abs(center[support_id]-override['real_target_rad'])>1e-6:
            raise ValueError('Unsupported or inconsistent real support pose override')
        data['support_pose_override']=override
    data['raw_prefix_recovery']=dict(source_status=manifest['status'],source_reason=manifest['reason'],
        source_duration_s=manifest['motion_end']-start,retained_start_s=0.,retained_end_s=end_seconds,
        raw_modified=False,complete_sweep=False,all_stream_brackets_and_gaps_checked=True)
    return data

