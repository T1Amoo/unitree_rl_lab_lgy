"""High-speed acquisition: offline by default; explicit execution waits for gamepad."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
from collect import EventLog
from protocol import ROOT,NAMES,DT,contract,write_json
from highspeed import Controller,CommandDispatcher,PUBLICATION_REVISION,PROFILE,fingerprint,load_plan,to_json

READINESS=ROOT/'reports/w1196_pace_retest_20261106/preparation/readiness.json'


def verify_readiness():
    d=json.loads(READINESS.read_text())
    if not d['offline_prepared'] or d['plan_sha256']!=fingerprint():raise ValueError('Offline preparation missing or plan changed')
    for path,sha in d['source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:raise ValueError('Prepared code changed: '+path)
    return d


def main(profile_module=None):
    controller_type=Controller if profile_module is None else profile_module.Controller
    load=load_plan if profile_module is None else profile_module.load_plan
    get_contract=contract if profile_module is None else profile_module.contract
    get_fingerprint=fingerprint if profile_module is None else profile_module.fingerprint
    check_ready=verify_readiness if profile_module is None else profile_module.verify_readiness
    readiness_path=READINESS if profile_module is None else profile_module.READINESS
    profile_name=PROFILE if profile_module is None else profile_module.PROFILE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--joint',choices=['L4','L6','R4','R6'] if profile_module is None else getattr(profile_module,'JOINT_CHOICES',NAMES),required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--check-only',action='store_true')
    p.add_argument('--mock',action='store_true');p.add_argument('--fast-mock',action='store_true')
    p.add_argument('--lower',type=float);p.add_argument('--upper',type=float);p.add_argument('--output',type=Path)
    if profile_module is not None and getattr(profile_module,'SUPPORTS_RESUME',True):p.add_argument('--resume-source',type=Path)
    a=p.parse_args()
    if a.fast_mock and not a.mock:p.error('Fast waveforms are restricted to isolated mock topics')
    cfg=get_contract();plan,steps=load(a.joint,fast_mock=a.fast_mock)
    if a.check_only or not a.execute:
        state=check_ready() if readiness_path.exists() else {'offline_prepared':False}
        print(json.dumps(dict(mode='offline; no ROS/devices',joint=a.joint,plan_sha256=get_fingerprint(),
             steps=[to_json(s) for s in steps],readiness=state),ensure_ascii=False,indent=2))
        if a.check_only and not state['offline_prepared']:raise SystemExit(2)
        return
    if a.output is None or a.lower is None or a.upper is None:p.error('Execution requires output and inspected lower/upper angles')
    if not a.mock:check_ready()
    engine=controller_type(a.joint,cfg,a.lower,a.upper,fast_mock=a.fast_mock)
    inherited={}
    if profile_module is not None and getattr(a,'resume_source',None) is not None:
        inherited=profile_module.resume_controller(engine,a.resume_source,synthetic=a.mock)
        steps=engine.steps
    a.output.mkdir(parents=True,exist_ok=False)
    sequence=dict(format=profile_name,joint=a.joint,plan_sha256=get_fingerprint(),status='waiting',synthetic=a.mock,
        pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        groups=[dict(directory=s['name'],group=s['group'],role=s['role'],status='planned',spec=to_json(s)) for s in steps])
    if inherited:
        sequence.update(resume_source=str(a.resume_source.resolve()),
                        resume_source_relative=os.path.relpath(a.resume_source.resolve(),a.output.resolve()),
                        inherited_completed_records=inherited)
    write_json(a.output/'sequence.json',sequence)
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState,Imu,Joy
    from std_msgs.msg import Float64MultiArray
    from rl_real_py.hardware_adapter import joint_order,imu_to_body
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    node=rclpy.create_node('w1196_pace_highspeed',enable_rosout=False,start_parameter_services=False)
    topics={k:('/pace_test'+v if a.mock else v) for k,v in cfg['topics'].items()}
    pub=node.create_publisher(Float64MultiArray,topics['command'],10)
    dispatcher=CommandDispatcher()
    def publish(target):
        msg=Float64MultiArray();msg.data=target.tolist();pub.publish(msg)
    latest={};writers=[];writer=None;manifest=None;folder=None;counts={};done_at=None

    def save():
        sequence.update(status=engine.state,current_group=engine.index+1,reason=engine.reason,
                        completed_records=list(engine.completed))
        if manifest is not None:
            manifest['message_counts']=counts;write_json(folder/'manifest.json',manifest)
        write_json(a.output/'sequence.json',sequence)

    def receive(kind,msg):
        now=time.monotonic();e=dict(kind=kind,t=now)
        try:
            if kind=='joint':
                order=joint_order(msg.name,NAMES);q=np.asarray(msg.position)[order];dq=np.asarray(msg.velocity)[order]
                if not np.isfinite([q,dq]).all():raise ValueError('Nonfinite joints')
                e.update(names=NAMES,q=q.tolist(),dq=dq.tolist(),effort=np.asarray(msg.effort)[order].tolist() if len(msg.effort)==12 else [],stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec)
            elif kind=='imu':
                q,w=imu_to_body([msg.orientation.w,msg.orientation.x,msg.orientation.y,msg.orientation.z],
                    [msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z],cfg['hardware']['imu_to_body_wxyz'] if not a.mock else [1.,0.,0.,0.])
                e.update(quaternion=q.tolist() if hasattr(q,'tolist') else q,omega=w.tolist() if hasattr(w,'tolist') else w,
                         acceleration_raw=[msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z])
            elif kind=='health':
                h=np.asarray(msg.data).reshape(12,4)
                if not np.isfinite(h).all():raise ValueError('Nonfinite health')
                e['values']=h.tolist()
            else:
                if len(msg.axes)!=6 or len(msg.buttons)<15 or not np.isfinite(msg.axes).all():raise ValueError('Invalid gamepad')
                e.update(axes=list(msg.axes),buttons=list(msg.buttons))
            latest[kind]=e
            if writer:counts[kind]=counts.get(kind,0)+1;writer.put(e)
        except (ValueError,TypeError,IndexError,KeyError):
            latest.pop(kind,None)
            if engine.state!='waiting':engine.stop('invalid '+kind,now)

    subs=[node.create_subscription(typ,topics[key],lambda m,k=kind:receive(k,m),20) for kind,typ,key in
        [('joint',JointState,'joint_state'),('imu',Imu,'imu'),('health',Float64MultiArray,'motor_health'),('joy',Joy,'gamepad')]]
    print('[PACE 高速] 等待 LB+START：4秒回位；就绪后松开再按 START。B中断整套并保持目标。IMU幅值只记录。',flush=True)
    print('[PACE 姿态] '+getattr(engine,'startup_description',f'测试 {engine.joint}；对侧 {engine.support_joint} 回位目标 {engine.support_degrees:+d}°；其余关节按默认姿态保持。'),flush=True)
    next_tick=time.monotonic();next_graph=next_tick;unique=True
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.001);now=time.monotonic()
            if now>=next_graph:unique=node.count_publishers(topics['command'])==1;next_graph=now+.1
            if now<next_tick:continue
            next_tick=now+DT
            for w in writers:
                if w.error:raise RuntimeError('Log write failed: '+str(w.error))
            events=dispatcher.tick(engine,now,latest,publish,unique=unique)
            for e in events:
                if e['kind'] in ('command_candidate','command'):
                    if writer:writer.put(e)
                    continue
                index=e['index'];step=engine.steps[index];entry=sequence['groups'][index]
                if e['kind']=='record_open':
                    if writer:writer.finish()
                    folder=a.output/step['name'];folder.mkdir(exist_ok=False)
                    writer=EventLog(folder/'events.jsonl');writers.append(writer);counts={}
                    manifest=dict(format_version=1,profile=profile_name,status='positioning',contract=cfg,chirp=asdict(step['wave']),
                        synthetic=a.mock,plan_sha256=get_fingerprint(),center=engine.center.tolist(),
                        sequence=dict(root=str(a.output),index=index+1,count=len(steps),group=step['group'],role=step['role'],record_id=step['name']),
                        clearance_window=[a.lower,a.upper],support_pose_override=dict(joint=engine.support_joint,
                            real_target_rad=float(engine.prepared[NAMES.index(engine.support_joint)]),simulation_target_rad=cfg['default_joint_pos'][NAMES.index(engine.support_joint)],purpose='operator support fixture; tested leg unchanged'),
                        base_rotation_handling=dict(runtime_abort=False),base_angular_velocity_handling=dict(runtime_abort=False,start_gate=False),
                        publication=dict(revision=PUBLICATION_REVISION,
                            command='ROS publish returned; not a firmware acknowledgement',
                            rejected_target='immediate stop; freeze last published target'))
                    if engine.support_degrees==0:
                        manifest.pop('support_pose_override')
                        manifest['preparation_pose']=dict(joint_positions=engine.prepared.tolist(),opposite_joint=engine.support_joint,opposite_joint_degrees=0)
                    if hasattr(engine,'record_metadata'):manifest.update(engine.record_metadata())
                    if 'selected_reference' in step:manifest['selected_reference']=step['selected_reference']
                    entry['status']='positioning'
                elif e['kind']=='record_started':
                    manifest.update(status='running',motion_start=now,center=e['center'],base_quaternion=e['base_quaternion'],sweep_initial_q=e['initial_q'],sweep_initial_dq=e['initial_dq'],guards=e['limits']);entry['status']='running'
                elif e['kind']=='record_complete':
                    manifest.update(status='complete',motion_end=now);entry['status']='complete'
                elif e['kind']=='aborted':
                    if manifest is not None and manifest['status']!='complete':manifest.update(status='aborted',reason=e['reason'],motion_end=now);entry['status']='aborted'
                elif e['kind'] in ('command_rejected','stop_snapshot','publication_failed'):
                    sequence['stop_diagnostic']=e
                    if manifest is not None:manifest['stop_diagnostic']=e
                if writer:writer.put(dict(e,event_type=e['kind'],kind='controller_event'))
                if e['kind'] not in ('refused',):save()
                print('[PACE 高速] '+json.dumps(e,ensure_ascii=False),flush=True)
            if engine.state in ('complete','aborted'):
                if done_at is None:done_at=now;save()
                # Keep hold commands active but close the finite experimental log.
                # Otherwise post-test holding can add gigabytes to the last record.
                if writer is not None:writer.finish();writer=None
                if a.mock and now-done_at>1:break
    except KeyboardInterrupt:
        engine.stop('operator closed process',time.monotonic())
        if manifest is not None and manifest['status']!='complete':
            manifest.update(status='aborted',reason=engine.reason)
            sequence['groups'][engine.index]['status']='aborted'
    except BaseException as e:
        engine.stop('collector exception: '+str(e),time.monotonic())
        if manifest is not None and manifest['status']!='complete':
            manifest.update(status='aborted',reason=engine.reason)
            sequence['groups'][engine.index]['status']='aborted'
        raise
    finally:
        save()
        try:
            for w in writers:w.close()
        finally:node.destroy_node();rclpy.shutdown()
    if engine.state!='complete':raise SystemExit(2)


if __name__=='__main__':main()
