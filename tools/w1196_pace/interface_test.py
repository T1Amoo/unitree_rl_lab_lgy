"""Exercise the actual collector against a ROS mock on isolated topics/domain; no device I/O."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
from protocol import ROOT,NAMES,contract,write_json


def run_case(folder,case):
    os.environ['ROS_LOCALHOST_ONLY']='1'
    import rclpy
    from sensor_msgs.msg import JointState,Imu,Joy
    from std_msgs.msg import Float64MultiArray
    # Even a configuration mistake cannot address /dog_joint_pos: all topics are prefixed.
    rclpy.init(domain_id=62)
    node=rclpy.create_node('pace_mock_plant',enable_rosout=False,start_parameter_services=False)
    pubs={key:node.create_publisher(typ,'/pace_test'+topic,10) for key,typ,topic in
          [('joint',JointState,'/left_joint_states'),('imu',Imu,'/imu'),
           ('health',Float64MultiArray,'/sysid_motor_health'),('joy',Joy,'/gamepad')]}
    rogue=node.create_publisher(Float64MultiArray,'/pace_test/dog_joint_pos',10) if case=='competing_publisher' else None
    training=case.startswith('training_')
    goal=np.asarray(contract()['default_joint_pos']);q=goal.copy()
    if training:q+=.02;q[4]+=.06
    initial=q.copy();target=q.copy();received=[];first_command=[None];ready_seen=None
    def command(msg):
        target[:]=msg.data;received.append((time.monotonic(),list(msg.data)))
        if first_command[0] is None:first_command[0]=time.monotonic()
    sub=node.create_subscription(Float64MultiArray,'/pace_test/dog_joint_pos',command,10)
    log_path=folder/(case+'.log');recording=folder/case
    cmd=[sys.executable,str(ROOT/'tools/w1196_pace/collect.py'),'--mock','--execute',
         '--pose','training' if training else 'current',
         '--joint','L1','--lower','-.3','--upper','.2','--duration','2','--before','1','--after','1',
         '--taper','.5','--f0','.5','--f1','2','--output',str(recording)]
    env={**os.environ,'ROS_DOMAIN_ID':'62','ROS_LOCALHOST_ONLY':'1','PYTHONUNBUFFERED':'1'}
    with log_path.open('w') as log:
        process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        start=time.monotonic();last=start;next_joy=start
        try:
            while time.monotonic()-start<30 and process.poll() is None:
                rclpy.spin_once(node,timeout_sec=.001)
                now=time.monotonic()
                if now-last<.005:continue
                elapsed=now-start;dt=now-last;last=now
                old=q.copy()
                if case!='training_never_settles':q[:]+=np.clip(dt/.04,0,1)*(target-q)
                m=JointState();m.header.stamp=node.get_clock().now().to_msg()
                # Shuffled joint message order is intentional; collector must align by name.
                order=list(reversed(range(12)))
                m.name=[NAMES[i] for i in order];m.position=q[order].tolist()
                m.velocity=((q-old)/dt)[order].tolist();m.effort=[0.]*12;pubs['joint'].publish(m)
                m=Float64MultiArray();m.data=np.tile([.001,1.,30.,25.],12).tolist();pubs['health'].publish(m)
                m=Imu();m.orientation.w=1.
                if case=='training_orientation_adjustment':
                    yaw=float(np.clip((elapsed-4)*.2,0.,.4))
                    m.orientation.w=float(np.cos(yaw/2));m.orientation.z=float(np.sin(yaw/2))
                    m.angular_velocity.z=.2 if 4<elapsed<6 else 0.
                if case=='training_body_motion':
                    yaw=max(0.,elapsed-4)*.8
                    m.orientation.w=float(np.cos(yaw/2));m.orientation.z=float(np.sin(yaw/2))
                    m.angular_velocity.z=.8 if elapsed>4 else 0.
                pubs['imu'].publish(m)
                drop=case in ('joy_loss','training_joy_loss') and first_command[0] is not None and now-first_command[0]>.4
                if now>=next_joy and not drop:
                    m=Joy();m.axes=[0.]*6;m.buttons=[0]*15
                    if training:
                        state=json.loads((recording/'manifest.json').read_text()) if (recording/'manifest.json').exists() else {}
                        if state.get('status')=='ready' and ready_seen is None:ready_seen=now
                        # A premature START must produce no targets and no sweep.
                        if 2.3<elapsed<2.55:m.buttons[6]=1
                        if 3<elapsed<3.25:m.buttons[6]=m.buttons[9]=1
                        if case=='training_held_combo' and elapsed>3:
                            # Drop LB while holding START across readiness: no new START edge.
                            m.buttons[6]=1;m.buttons[9]=int(ready_seen is None)
                        if case in ('training_normal','training_orientation_adjustment','training_body_motion') and ready_seen is not None and .3<now-ready_seen<.55:
                            m.buttons[6]=1
                        if case=='training_abort' and first_command[0] is not None and now-first_command[0]>.4:
                            m.buttons[1]=1
                    else:
                        pressed=(elapsed<3 or 3.3<elapsed<3.55) if case=='held_on_connect' else (3<elapsed<3.25)
                        if pressed:m.buttons[6]=1
                    pubs['joy'].publish(m);next_joy=now+.04
                if case=='competing_publisher' and elapsed>5:
                    process.send_signal(signal.SIGINT);break
                if case=='training_held_combo' and ready_seen is not None and now-ready_seen>1.:
                    process.send_signal(signal.SIGINT);break
            if process.poll() is None:
                try:process.wait(timeout=2)
                except subprocess.TimeoutExpired:process.send_signal(signal.SIGINT);process.wait(timeout=3)
        finally:
            if process.poll() is None:process.kill();process.wait()
            node.destroy_node();rclpy.shutdown()
    manifest=json.loads((recording/'manifest.json').read_text())
    result={'case':case,'exit':process.returncode,'status':manifest['status'],'commands':len(received)}
    if case=='training_body_motion':
        assert process.returncode==0 and manifest['status']=='complete',log_path.read_text()
        assert manifest['base_angular_velocity_handling']['runtime_abort'] is False
        assert manifest['base_angular_velocity_handling']['start_gate'] is False
        from dataset import convert
        try:convert(recording)
        except ValueError as e:
            assert 'Base moved too much' in str(e),str(e)
            result['fixed_base_fit_rejected']=True
        else:raise AssertionError('Moving-base recording must not silently enter fixed-base fitting')
        result['body_motion_did_not_block_start_or_abort']=True
    elif case in ('normal','held_on_connect','training_normal','training_orientation_adjustment'):
        assert process.returncode==0 and manifest['status']=='complete',log_path.read_text()
        from dataset import convert
        data=convert(recording)
        result['quality']=data['quality']
        assert max(abs(data['des_dof_pos'][:,0]-manifest['center'][0]))<=.030001
        if training:
            np.testing.assert_allclose(manifest['center'],goal)
            np.testing.assert_allclose(received[0][1],initial)
            assert received[0][0]-start>=3,'Premature START must not publish targets'
            assert manifest['motion_start']-manifest['preparation_end']>=2.
            rows=[json.loads(x) for x in (recording/'events.jsonl').read_text().splitlines()]
            preparation=[e for e in rows if e['kind']=='command' and e['state']=='positioning']
            delta=np.diff(np.asarray([e['q'] for e in preparation]),axis=0)
            speed=np.max(np.abs(delta/np.diff([e['t'] for e in preparation])[:,None]))
            assert speed<=.200001,speed
            assert '先按 LB+START' in log_path.read_text()
            result['preparation_peak_target_speed']=float(speed)
            result['preparation_excluded_from_fit']=True
            if case=='training_orientation_adjustment':
                from protocol import rotation_distance
                assert rotation_distance(manifest['preparation_base_quaternion'],manifest['base_quaternion'])>.35
                assert manifest['base_rotation_handling']['runtime_abort'] is False
                assert data['quality']['max_base_rotation_rad']<1e-5
                result['orientation_adjustment_did_not_abort']=True
                result['sweep_orientation_reference_reset']=True
        if case=='held_on_connect':
            assert received[0][0]-start>=3.3,'Holding START at connection must not trigger motion'
            result['first_command_after_release_s']=received[0][0]-start
    elif case in ('joy_loss','training_joy_loss'):
        assert process.returncode==2 and manifest['status']=='aborted',log_path.read_text()
        assert 'joy' in manifest['reason'],manifest
    elif training:
        assert process.returncode==2 and manifest['status']=='aborted',log_path.read_text()
        assert 'motion_start' not in manifest,'No sweep before a separate fresh START'
        expected={'training_abort':'B 中断','training_never_settles':'15 秒内稳定',
                  'training_held_combo':'操作者关闭'}[case]
        assert expected in manifest['reason'],manifest
        result['reason']=manifest['reason']
    else:
        assert not received,received[:3]
        assert '其他发布者' in log_path.read_text(),log_path.read_text()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for case in ('normal','held_on_connect','joy_loss','competing_publisher',
                 'training_normal','training_held_combo','training_abort','training_joy_loss','training_never_settles',
                 'training_orientation_adjustment','training_body_motion'):
        result=run_case(a.output,case);results.append(result);print(json.dumps(result),flush=True)
    write_json(a.output/'result.json',{'passed':True,'hardware_io':False,'cases':results})


if __name__=='__main__':main()
