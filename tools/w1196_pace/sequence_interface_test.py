"""Actual sequence collector on isolated ROS domain 63 and /pace_test topics."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
from protocol import ROOT,NAMES,contract,write_json,support_pose,support_selection
from sequence import SEQUENCE_NAMES,plan_for


def run_case(folder,case,sequence_name='baseline7',joint='R5',support_l2_deg=0,support_r2_deg=0):
    os.environ['ROS_LOCALHOST_ONLY']='1'
    import rclpy
    from sensor_msgs.msg import JointState,Imu,Joy
    from std_msgs.msg import Float64MultiArray
    rclpy.init(domain_id=63)
    node=rclpy.create_node('pace_sequence_mock',enable_rosout=False,start_parameter_services=False)
    pubs={k:node.create_publisher(typ,'/pace_test'+topic,20) for k,typ,topic in [
        ('joint',JointState,'/left_joint_states'),('health',Float64MultiArray,'/sysid_motor_health'),
        ('imu',Imu,'/imu'),('joy',Joy,'/gamepad')]}
    active=NAMES.index(joint)
    support_joint,degrees=support_selection(joint,'training',support_l2_deg,support_r2_deg)
    support_id=NAMES.index(support_joint)
    goal=support_pose(contract(),degrees,joint=support_joint)
    q=np.array(contract()['default_joint_pos']);q[active]+=.02
    # The active L2 test starts near zero, inside its inspected sweep window.
    # Other left-leg tests also exercise changing the previous L2 support pose.
    if support_r2_deg and joint!='L2':q[1]=np.pi/2
    target=q.copy();commands=[];ready_at=None;pressed_start=False;fault_at=None;rogue=None
    def receive(msg):
        target[:]=msg.data;commands.append((time.monotonic(),list(msg.data)))
    sub=node.create_subscription(Float64MultiArray,'/pace_test/dog_joint_pos',receive,20)
    recording=folder/case;log_path=folder/(case+'.log')
    argv=[sys.executable,str(ROOT/'tools/w1196_pace/collect.py'),'--mock','--fast-mock-sequence',
        '--sequence',sequence_name,'--execute','--pose','training','--joint',joint,
        '--lower',str(goal[active]-.06),'--upper',str(goal[active]+.06),
        '--output',str(recording)]
    if support_l2_deg:argv+=['--support-l2-deg',str(support_l2_deg)]
    if support_r2_deg:argv+=['--support-r2-deg',str(support_r2_deg)]
    env={**os.environ,'ROS_DOMAIN_ID':'63','ROS_LOCALHOST_ONLY':'1','PYTHONUNBUFFERED':'1'}
    with log_path.open('w') as log:
        proc=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env)
        start=time.monotonic();last=start;next_joy=start;seq={}
        try:
            while proc.poll() is None and time.monotonic()-start<85:
                rclpy.spin_once(node,timeout_sec=.001);now=time.monotonic()
                if now-last<.005:continue
                dt=now-last;last=now;elapsed=now-start
                meta=recording/'sequence.json'
                if meta.exists():seq=json.loads(meta.read_text())
                if seq.get('status')=='ready' and ready_at is None:ready_at=now
                if case in ('abort_between','joy_loss_between','competing_between') and seq.get('status')=='intermission' and fault_at is None:fault_at=now
                if case=='abort_running' and seq.get('status')=='running' and seq.get('current_group')==2 and fault_at is None:fault_at=now
                if case=='competing_between' and fault_at is not None and rogue is None:
                    rogue=node.create_publisher(Float64MultiArray,'/pace_test/dog_joint_pos',10)
                old=q.copy();q[:]+=min(dt/.025,1.)*(target-q)
                msg=JointState();msg.name=NAMES[::-1];msg.position=q[::-1].tolist();msg.velocity=((q-old)/dt)[::-1].tolist();msg.effort=[0.]*12
                msg.header.stamp=node.get_clock().now().to_msg();pubs['joint'].publish(msg)
                msg=Float64MultiArray();msg.data=np.tile([.001,1.,30.,25.],12).tolist();pubs['health'].publish(msg)
                msg=Imu();msg.orientation.w=1.
                # Reconfirm explicitly requested record-only base magnitude handling.
                if case=='body_motion':
                    yaw=.8*elapsed;msg.orientation.w=float(np.cos(yaw/2));msg.orientation.z=float(np.sin(yaw/2));msg.angular_velocity.z=.8
                pubs['imu'].publish(msg)
                if now>=next_joy and not (case=='joy_loss_between' and fault_at is not None):
                    msg=Joy();msg.axes=[0.]*6;msg.buttons=[0]*15
                    if 2.3<elapsed<2.5:msg.buttons[6]=1  # premature START must not move
                    if 3<elapsed<3.25:msg.buttons[6]=msg.buttons[9]=1
                    if ready_at is not None and .3<now-ready_at<.55:msg.buttons[6]=1;pressed_start=True
                    if case.startswith('abort_') and fault_at is not None:msg.buttons[1]=1
                    pubs['joy'].publish(msg);next_joy=now+.04
            if proc.poll() is None:proc.send_signal(signal.SIGINT)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            node.destroy_node();rclpy.shutdown()
    seq=json.loads((recording/'sequence.json').read_text());assert pressed_start
    assert commands and commands[0][0]-start>=3,log_path.read_text()
    expected_plan=plan_for(sequence_name,joint,fast_mock=True)
    assert [g['directory'] for g in seq['groups']]==[n for n,_,_ in expected_plan]
    assert seq['plan']==sequence_name and seq['joint']==joint
    result={'case':case,'sequence':sequence_name,'joint':joint,'status':seq['status'],'exit':proc.returncode,'groups':seq['groups']}
    if case in ('normal','body_motion'):
        assert proc.returncode==0 and seq['status']=='complete',log_path.read_text()
        from dataset import convert
        previous_end=None
        for i,(name,role,spec) in enumerate(expected_plan):
            path=recording/name;m=json.loads((path/'manifest.json').read_text())
            assert m['status']=='complete' and m['sequence']['index']==i+1 and m['sequence']['role']==role
            assert abs(m['motion_end']-m['motion_start']-spec.total)<.025
            if previous_end is not None:assert m['motion_start']-previous_end>=3.
            previous_end=m['motion_end']
            if case=='normal':
                data=convert(path)
                other=[j for j in range(12) if j!=active]
                np.testing.assert_allclose(data['des_dof_pos'][:,other],np.tile(goal[other],(len(data['time']),1)))
                if degrees:
                    from replay_support import replay_inputs
                    sim_target,sim_initial,sim_velocity=replay_inputs(data)
                    assert np.max(np.abs(sim_target[:,support_id]))<1e-8 and sim_initial[support_id]==0 and sim_velocity[support_id]==0
                    np.testing.assert_array_equal(sim_target[:,active],data['des_dof_pos'][:,active])
                    assert abs(data['des_dof_pos'][0,support_id]-np.deg2rad(degrees))<1e-8
                    if support_r2_deg and joint!='L2':assert np.max(np.abs(data['des_dof_pos'][:,1]))<1e-8
                    if i==0:
                        assert abs(m['preparation_duration']-4.)<1e-6
                        assert 4.<=m['preparation_end']-m['preparation_start']<4.025
            else:
                try:convert(path)
                except ValueError as e:assert 'Base moved too much' in str(e),str(e)
                else:raise AssertionError('Moving-base quality must still be rejected')
        result['separate_complete_recordings_verified']=len(expected_plan)
    else:
        assert proc.returncode==2 and seq['status']=='aborted',log_path.read_text()
        assert seq['groups'][0]['status']=='complete'
        for entry in seq['groups'][2:]:assert entry['status']=='planned'
        assert not (recording/seq['groups'][2]['directory']).exists()
        expected={'abort_between':'B 中断','abort_running':'B 中断','joy_loss_between':'joy','competing_between':'其他发布者'}[case]
        assert expected in seq['reason'],seq
        if case=='abort_running':assert seq['groups'][1]['status']=='aborted'
        result['later_groups_not_started']=True
    print(json.dumps(result),flush=True);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['normal','abort_between','abort_running','joy_loss_between','competing_between','body_motion'])
    p.add_argument('--sequence',choices=SEQUENCE_NAMES,default='baseline7')
    p.add_argument('--joint',choices=NAMES,default='R5')
    p.add_argument('--support-l2-deg',type=int,choices=(0,90),default=0)
    p.add_argument('--support-r2-deg',type=int,choices=(0,-90),default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    results=[run_case(a.output,c,a.sequence,a.joint,a.support_l2_deg,a.support_r2_deg) for c in a.cases]
    write_json(a.output/'result.json',{'passed':True,'hardware_io':False,'cases':results})

if __name__=='__main__':main()
