"""ROS 2 single-joint chirp. LB+START prepares training pose; START sweeps; B aborts."""
import argparse
from dataclasses import asdict
from copy import deepcopy
import json
import os
from pathlib import Path
import queue
import signal
import threading
import time

import numpy as np
from protocol import (Chirp, DT, NAMES, ROOT, Guards, Preparation, add_pose_args, add_chirp_args, chirp_from_args,
                      contract, guard_reason, write_json, support_pose, support_preparation, support_selection)
from sequence import SEQUENCE_NAMES,plan_for


class EventLog:
    def __init__(self,path):
        self.queue=queue.SimpleQueue();self.error=None;self.closed=False
        self.stream=Path(path).open('x')
        self.thread=threading.Thread(target=self.write,daemon=True);self.thread.start()

    def write(self):
        try:
            while True:
                row=self.queue.get()
                if row is None:break
                self.stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        except Exception as e:self.error=e
        finally:self.stream.close()

    def put(self,row):
        if self.error:raise RuntimeError(f'Log write failed: {self.error}')
        if not self.closed:self.queue.put(row)

    def finish(self):
        if not self.closed:
            self.closed=True;self.queue.put(None)

    def close(self):
        self.finish();self.thread.join(timeout=10)
        if self.thread.is_alive() or self.error:raise RuntimeError(f'Log not saved: {self.error}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_chirp_args(p)
    add_pose_args(p)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true');mode.add_argument('--check-only',action='store_true')
    p.add_argument('--observe-seconds',type=float,default=5.)
    p.add_argument('--lower',type=float);p.add_argument('--upper',type=float)
    p.add_argument('--output',type=Path)
    p.add_argument('--mock',action='store_true',help='Use /pace_test/* topics; no hardware topics')
    p.add_argument('--sequence',choices=SEQUENCE_NAMES,help='baseline7: all groups; highfreq3: original groups 5, 6, 7')
    p.add_argument('--fast-mock-sequence',action='store_true',help='Short sequence, isolated mock topics only')
    a=p.parse_args();spec=chirp_from_args(a);cfg=contract()
    try:support_joint,support_degrees=support_selection(a.joint,a.pose,a.support_l2_deg,a.support_r2_deg)
    except ValueError as e:p.error(str(e))
    support_id=NAMES.index(support_joint);prep=support_preparation(support_degrees)
    preparation_goal=support_pose(cfg,support_degrees,joint=support_joint)
    pose_label=f'实机固定姿态（{support_joint}={support_degrees:+d}°，其余为训练默认值）' if support_degrees else '训练默认姿态'
    if a.fast_mock_sequence and not (a.mock and a.sequence):p.error('--fast-mock-sequence requires --mock --sequence')
    if a.sequence and a.pose!='training':p.error('Sequences require --pose training')
    if a.sequence and not (a.execute or a.check_only):p.error('Sequences require --execute or --check-only')
    plan=plan_for(a.sequence,a.joint,fast_mock=a.fast_mock_sequence) if a.sequence else None
    if plan:spec=plan[0][2]
    if a.check_only:
        print(json.dumps({'mode':'offline; no ROS node or hardware','chirp':asdict(spec),
                          'sequence':[{'name':n,'role':r,'chirp':asdict(s)} for n,r,s in plan] if plan else None,
                          'peak_target_velocity':spec.peak_speed(),'contract':cfg,
                          'pose':a.pose,'preparation':asdict(prep),'real_preparation_pose':preparation_goal.tolist(),
                          'simulation_default_pose':cfg['default_joint_pos']},indent=2));return
    if a.output is None:p.error('--output is required')
    if a.execute and (a.lower is None or a.upper is None):p.error('--execute requires --lower and --upper in model-joint radians')
    if not 1 <= a.observe_seconds <= 60:p.error('--observe-seconds must be 1..60')
    if plan:
        for _,_,s in plan:s.check_window(preparation_goal,a.lower,a.upper)
    a.output.mkdir(parents=True,exist_ok=False)
    manifest={'format_version':1,'status':'waiting' if a.execute else 'observe',
              'contract':cfg,'chirp':asdict(spec),'guards':asdict(Guards()),'synthetic':a.mock,
              'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
              'pid':os.getpid(),'clearance_window':[a.lower,a.upper],
              'pose_mode':a.pose,'preparation':asdict(prep),'manual_wait_timeout_s':None,
              'base_rotation_handling':{'runtime_abort':False,'fitting_limit_rad':.12,'reference':'formal sweep start'},
              'base_angular_velocity_handling':{'runtime_abort':False,'start_gate':False,'fitting_limit_rad_s':.25},
              'support':'suspended; operator steadies waist; fixed-base approximation requires IMU quality gate'}
    if support_degrees:
        manifest['support_pose_override']={'joint':support_joint,'real_target_rad':float(preparation_goal[support_id]),
            'simulation_target_rad':cfg['default_joint_pos'][support_id],'purpose':'operator support fixture; tested leg unchanged'}
    template=deepcopy(manifest);group_index=0;retired_logs=[];intermission_start=None;next_group_pending=False
    sequence_record=None;recording=a.output
    if plan:
        sequence_record={'format':'pace_sequence_v1','status':'waiting','joint':a.joint,'plan':a.sequence,
            'automatic_sequence':True,'intermission_min_s':3.,'stable_seconds':prep.stable_seconds,
            'boot_id':manifest['boot_id'],'pid':os.getpid(),'synthetic':a.mock,
            'groups':[{'directory':n,'role':r,'chirp':asdict(s),'status':'planned'} for n,r,s in plan]}
        recording=a.output/plan[0][0];recording.mkdir()
        manifest['sequence']={'root':str(a.output),'index':1,'count':len(plan),'role':plan[0][1]}
        sequence_record['groups'][0]['status']='waiting'
        write_json(a.output/'sequence.json',sequence_record)
    write_json(recording/'manifest.json',manifest)
    log=EventLog(recording/'events.jsonl')
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState,Imu,Joy
    from std_msgs.msg import Float64MultiArray
    from rl_real_py.hardware_adapter import joint_order,imu_to_body
    # Keep shutdown in this thread so manifests/logs close before the ROS context.
    # The default rclpy signal handler can invalidate the context during spin_once.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    def interrupt(signum, frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    node=rclpy.create_node('w1196_pace_collect',enable_rosout=False,start_parameter_services=False)
    topics={k:('/pace_test'+v if a.mock else v) for k,v in cfg['topics'].items()}
    latest={};counts={};previous=[];seen_release=False;state='waiting';target=None;center=None;ref=None
    started=time.monotonic();motion_start=None;last_sent=None;finished_at=None;failure=None
    initial=None;prep_start=None;prep_duration=None;stable_since=None
    active_states=('waiting','positioning','settling','ready','running','intermission')
    publisher=node.create_publisher(Float64MultiArray,topics['command'],10) if a.execute else None

    def save():
        write_json(recording/'manifest.json',manifest)
        if sequence_record is not None:
            sequence_record['groups'][group_index]['status']=manifest['status']
            sequence_record['current_group']=group_index+1
            if sequence_record['status']!='complete':sequence_record['status']=('aborted' if state=='stopped' else state)
            if failure:sequence_record['reason']=failure
            write_json(a.output/'sequence.json',sequence_record)

    def stop(reason):
        nonlocal state,finished_at,failure
        if state in active_states and manifest['status']!='complete':
            manifest.update(status='aborted',reason=reason,abort_time=time.monotonic())
            if motion_start is not None:manifest['motion_end']=time.monotonic()
        was_complete=state=='complete'
        state='stopped';failure=reason;finished_at=time.monotonic()
        if not was_complete:save()
        print('[PACE 停止锁存] '+reason+'；有有效反馈时保持最后目标。此次不会自动重新扫频。',flush=True)

    def begin_sweep():
        nonlocal ref,target,motion_start,state
        ref=latest['imu']['quaternion'];target=center.copy();motion_start=None
        manifest.update(status='running',center=center.tolist(),base_quaternion=ref)
        state='running'
        if sequence_record is not None:sequence_record.setdefault('operator_start_time',time.monotonic())
        label=f'第 {group_index+1}/{len(plan)} 组 ' if plan else ''
        print(f'[PACE] {label}{spec.joint} 开始，保持 {spec.before}s 后扫频；B 中断整套流程。',flush=True)

    def open_next_recording():
        nonlocal manifest,log,recording,group_index,spec,counts,motion_start,next_group_pending
        manifest['message_counts']=counts;save()
        log.finish();retired_logs.append(log)  # Never wait for disk flush in the control loop.
        group_index+=1;name,role,spec=plan[group_index]
        recording=a.output/name;recording.mkdir(exist_ok=False)
        manifest=deepcopy(template);manifest.update(status='intermission',chirp=asdict(spec),center=center.tolist(),
            sequence={'root':str(a.output),'index':group_index+1,'count':len(plan),'role':role})
        log=EventLog(recording/'events.jsonl');counts={};motion_start=None;next_group_pending=False;save()

    def receive(kind,msg):
        nonlocal previous,seen_release,state,target,center,ref,motion_start,last_sent
        nonlocal initial,prep_start,prep_duration,stable_since
        now=time.monotonic()
        event={'kind':kind,'t':now}
        try:
            if kind=='joint':
                order=joint_order(msg.name,NAMES)
                q=np.asarray(msg.position)[order];dq=np.asarray(msg.velocity)[order]
                if not np.isfinite([q,dq]).all():raise ValueError('nonfinite joints')
                effort=np.asarray(msg.effort)[order].tolist() if len(msg.effort)==12 else []
                event.update(names=NAMES,q=q.tolist(),dq=dq.tolist(),effort=effort,
                             stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec)
            elif kind=='health':
                h=np.asarray(msg.data).reshape(12,4)
                if not np.isfinite(h).all():raise ValueError('nonfinite health')
                event['values']=h.tolist()
            elif kind=='imu':
                q,w=imu_to_body([msg.orientation.w,msg.orientation.x,msg.orientation.y,msg.orientation.z],
                               [msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z],
                               cfg['hardware']['imu_to_body_wxyz'] if not a.mock else [1.,0.,0.,0.])
                event.update(quaternion=q.tolist(),omega=w.tolist(),
                             acceleration_raw=[msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z])
            elif kind=='command':event['q']=list(msg.data)
            else:
                if len(msg.axes)!=6 or len(msg.buttons)<15 or not np.isfinite(msg.axes).all():
                    raise ValueError('invalid gamepad')
                event.update(axes=list(msg.axes),buttons=list(msg.buttons))
            latest[kind]=event;counts[kind]=counts.get(kind,0)+1;log.put(event)
            if kind=='joy' and a.execute:
                buttons=msg.buttons
                if not buttons[6] and not buttons[9]:seen_release=True
                pressed=lambda i:buttons[i] and (len(previous)<=i or not previous[i])
                if pressed(1):stop('操作员 B 中断')
                elif state in ('waiting','ready') and pressed(6):
                    prepare=bool(buttons[9])
                    reason=guard_reason(latest,now,target)
                    if prepare and (state!='waiting' or a.pose!='training'):reason='当前阶段不接受回位；本次不重复回位'
                    if not prepare and state=='waiting' and a.pose=='training':reason='先按 LB+START 回默认姿态，等待就绪后再单按 START'
                    if not seen_release:reason='先松开 LB 和 START，再重新按下'
                    if now-started<2:reason='等待 2 秒 ROS 发现和反馈'
                    if node.count_publishers(topics['command'])!=1:reason='控制话题存在其他发布者'
                    if any(abs(msg.axes[i])>.12 for i in (0,1,2)) or any(buttons[11:15]):reason='摇杆/方向键须回中'
                    if state=='ready' and reason is None and (stable_since is None or now-stable_since<prep.stable_seconds
                                           or not prep.settled(latest,center)):reason='默认姿态尚未持续稳定 2 秒'
                    if reason:print('[PACE 拒绝] '+reason,flush=True)
                    else:
                        measured=np.asarray(latest['joint']['q'],float)
                        center=preparation_goal.copy() if a.pose=='training' else measured.copy()
                        try:
                            for s in ([row[2] for row in plan] if plan else [spec]):s.check_window(center,a.lower,a.upper)
                            if not a.lower <= measured[NAMES.index(spec.joint)] <= a.upper:
                                raise ValueError('被测关节当前角度也须在已检查的窗口内，以覆盖回位路径')
                        except ValueError as e:print('[PACE 拒绝] '+str(e),flush=True)
                        else:
                            seen_release=False
                            if prepare:
                                initial=measured.copy();target=initial.copy();ref=latest['imu']['quaternion']
                                prep_duration=prep.duration(initial,center);prep_start=None;stable_since=None
                                manifest.update(status='positioning',initial_q=initial.tolist(),center=center.tolist(),
                                                preparation_duration=prep_duration,preparation_base_quaternion=ref)
                                state='positioning';last_sent=None
                                print(f'[PACE 回位] 全12关节缓慢回到{pose_label}，约 {prep_duration:.1f}s；'
                                      f'目标速度 ≤{prep.max_target_speed:g}rad/s。B 中断；到位后需单按 START 才扫频。',flush=True)
                            else:
                                begin_sweep()
                            save()
                previous=list(buttons)
        except (ValueError,IndexError,KeyError,TypeError) as e:
            latest.pop(kind,None)
            if state in active_states and state!='waiting':stop('无效 '+kind+': '+str(e))

    subscriptions=[node.create_subscription(typ,topics[key],lambda m,k=kind:receive(k,m),20)
        for kind,typ,key in [('joint',JointState,'joint_state'),('imu',Imu,'imu'),
                             ('health',Float64MultiArray,'motor_health'),('joy',Joy,'gamepad')]]
    if not a.execute:subscriptions.append(node.create_subscription(Float64MultiArray,topics['command'],lambda m:receive('command',m),20))
    print(f'[PACE 本次记录] {a.output}',flush=True)
    if support_degrees:print(f'[PACE 固定方式] 实机 {support_joint} 保持使能、目标{support_degrees:+d}°；其余关节为训练默认姿态。LB+START 约4秒回位，再稳定2秒；B可中断。仿真{support_joint}保留原默认角。',flush=True)
    if a.execute:print('[PACE IMU] 姿态角/角速度大小仅记录，不限制启动、不触发硬停；数据质量在采集后检查。',flush=True)
    if plan:print(f'[PACE 连续{len(plan)}组] '+('补录原第5→6→7组。' if a.sequence=='highfreq3' else '')+'LB+START 回位，就绪后单按 START 启动整套；组间保持至少3秒并等待关节稳定。B/失联中止全部后续组。',flush=True)
    print('[PACE] '+(('等待 LB+START 回默认姿态；稳定后松开，再单按 START 扫频。' if a.pose=='training' else '等待单按 START 扫频。')+
          '此时不发布目标，等待不自动超时。完成或中断后不自动重启。' if a.execute else '只读观察；未创建目标发布者。'),flush=True)
    next_tick=started;next_graph=started;next_prompt=started+30;graph_conflict=False
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.001)
            now=time.monotonic()
            for writer in [log,*retired_logs]:
                if writer.error:raise RuntimeError(str(writer.error))
            if not a.execute:
                if now-started>=a.observe_seconds:break
                continue
            if now>=next_graph:
                graph_conflict=node.count_publishers(topics['command'])!=1
                next_graph=now+.1
            if now>=next_prompt:
                if state=='waiting':
                    print('[PACE 等待] '+('LB+START 回默认姿态。' if a.pose=='training' else 'START 开始扫频。')+
                          '尚未发送位置目标；手动等待不超时。',flush=True)
                elif state=='ready':print('[PACE 就绪] 保持默认姿态，松开 LB/START 后单按 START 开始；B 中断。',flush=True)
                next_prompt=now+30
            if now<next_tick:continue
            next_tick=now+DT
            if state in ('positioning','settling','ready','running','intermission'):
                reason=guard_reason(latest,now,target)
                if graph_conflict:reason='控制话题存在其他发布者'
                if last_sent is not None and now-last_sent>.025:reason='控制调度间隔超过 25ms'
                if reason:stop(reason)
                else:
                    if state=='positioning':
                        if prep_start is None:
                            prep_start=now;manifest['preparation_start']=now;save()
                        target=prep.target(initial,center,now-prep_start)
                        if now-prep_start>=prep_duration:
                            target=center.copy();state='settling'
                            manifest.update(status='settling',preparation_end=now);save()
                            print('[PACE 回位] 目标已到默认姿态，等待关节位置/速度连续稳定 2 秒；机身晃动不作为启动门槛。',flush=True)
                    if state in ('settling','ready'):
                        if prep.settled(latest,center):
                            if stable_since is None:stable_since=now
                        else:stable_since=None
                        if state=='settling':
                            if stable_since is not None and now-stable_since>=prep.stable_seconds:
                                state='ready';seen_release=False
                                manifest.update(status='ready',ready_time=now,ready_q=latest['joint']['q']);save()
                                print('[PACE 就绪] 默认姿态已稳定；松开 LB/START 后单按 START 开始单关节扫频。',flush=True)
                            elif now-manifest['preparation_end']>prep.settling_timeout:stop('默认姿态未在 15 秒内稳定')
                    if state=='intermission':
                        if prep.settled(latest,center):
                            if stable_since is None:stable_since=now
                        else:stable_since=None
                        if next_group_pending and now-intermission_start>=1.:open_next_recording()
                        if not next_group_pending and now-intermission_start>=3. and stable_since is not None and now-stable_since>=prep.stable_seconds:
                            begin_sweep();save()
                        elif now-intermission_start>prep.settling_timeout:stop('组间默认姿态未在 15 秒内稳定')
                    if state=='running':
                        if motion_start is None:
                            motion_start=now
                            manifest.update(motion_start=now,sweep_initial_q=latest['joint']['q'],
                                            sweep_initial_dq=latest['joint']['dq']);save()
                        target=spec.target(center,now-motion_start)
                        if now-motion_start>=spec.total:
                            manifest.update(status='complete',motion_end=now);save()
                            if plan and group_index<len(plan)-1:
                                state='intermission';intermission_start=now;stable_since=None;next_group_pending=True
                                print(f'[PACE 组完成] 第 {group_index+1}/{len(plan)} 组已保存；保持默认姿态，稳定后自动下一组；B 中断。',flush=True)
                            else:
                                state='complete';finished_at=now
                                print('[PACE 完成] 全部记录完成；继续保持默认姿态，先扶稳再关闭程序。',flush=True)
                            save()
            if target is not None and not graph_conflict and guard_reason(latest,now,target,require_joy=False) is None:
                message=Float64MultiArray();message.data=target.tolist()
                log.put({'kind':'command','t':now,'q':list(message.data),'state':state})
                publisher.publish(message);last_sent=now
            if finished_at is not None and now-finished_at>1:
                log.close()
                if a.mock:break
    except KeyboardInterrupt:
        if state in active_states:stop('进程被操作者关闭')
    except Exception as error:
        if state in active_states:stop('采集异常: '+str(error))
        raise
    finally:
        manifest['message_counts']=counts
        if not a.execute:
            manifest['snapshot']=latest
            manifest['command_publishers']=[x.node_name for x in node.get_publishers_info_by_topic(topics['command'])]
            print(json.dumps({'mode':'observe','counts':counts,'joint_names':NAMES,
                'q_rad':latest.get('joint',{}).get('q'),
                'guard_check':guard_reason(latest,time.monotonic(),require_joy=False),
                'command_publishers':manifest['command_publishers']},indent=2,ensure_ascii=False),flush=True)
        save()
        try:
            for writer in [log,*retired_logs]:writer.close()
        finally:node.destroy_node();rclpy.shutdown()
    if a.execute and (manifest['status']!='complete' or (sequence_record and sequence_record['status']!='complete')):raise SystemExit(2)


if __name__=='__main__':main()
