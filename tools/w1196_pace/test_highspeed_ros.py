"""Run the real collector with simulated feedback on localhost-only ROS domain 77."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
from protocol import ROOT,NAMES,contract,write_json
from highspeed import Controller


def run(folder,joint,case):
    os.environ['ROS_LOCALHOST_ONLY']='1'
    import rclpy
    from sensor_msgs.msg import JointState,Imu,Joy
    from std_msgs.msg import Float64MultiArray
    rclpy.init(domain_id=77);node=rclpy.create_node('highspeed_mock',enable_rosout=False,start_parameter_services=False)
    pubs={k:node.create_publisher(typ,'/pace_test'+topic,20) for k,typ,topic in
          [('joint',JointState,'/left_joint_states'),('health',Float64MultiArray,'/sysid_motor_health'),('imu',Imu,'/imu'),('joy',Joy,'/gamepad')]}
    cfg=contract();q=np.array(cfg['default_joint_pos']);target=q.copy();commands=[]
    if case in ('preparation','outside_model'):
        q[:]=[-2.7,0,.18,1.9,-.67,.08,-2.7,-.47,-.16,1.89,-.65,-.14]
        if case=='outside_model':q[0]=3.4365224838256836
        target=q.copy()
    def receive(m):target[:]=m.data;commands.append((time.monotonic(),list(m.data)))
    sub=node.create_subscription(Float64MultiArray,'/pace_test/dog_joint_pos',receive,20)
    name=joint+'_'+case;out=folder/name;logpath=folder/(name+'.log')
    lo,hi=(.1,1.15) if joint.endswith('4') else (-.25,.25)
    args=[sys.executable,str(ROOT/'tools/w1196_pace/highspeed_collect.py'),'--joint',joint,'--mock','--fast-mock','--execute',
          '--lower',str(lo),'--upper',str(hi),'--output',str(out)]
    ready=None;fault=None;rogue=None;seq={}
    with logpath.open('x') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'ROS_DOMAIN_ID':'77','PYTHONUNBUFFERED':'1','ROS_LOCALHOST_ONLY':'1'})
        start=last=next_joy=time.monotonic()
        try:
            while proc.poll() is None and time.monotonic()-start<260:
                rclpy.spin_once(node,timeout_sec=.001);now=time.monotonic()
                if now-last<.005:continue
                dt=now-last;last=now;elapsed=now-start
                if (out/'sequence.json').exists():seq=json.loads((out/'sequence.json').read_text())
                if seq.get('status')=='ready' and ready is None:ready=now
                if (case=='preparation' and ready and now-ready>1) or (case=='outside_model' and elapsed>6):
                    proc.send_signal(signal.SIGINT);break
                trigger=seq.get('current_group')==3 and seq.get('status')=='running'
                if case not in ('normal','body_motion') and trigger and fault is None:fault=now
                if case=='competing' and fault and rogue is None:rogue=node.create_publisher(Float64MultiArray,'/pace_test/dog_joint_pos',10)
                # Interface mock only: exact first-order lag with bounded velocity.
                # Avoid Euler catch-up spikes from desktop scheduling jitter.
                old=q.copy();velocity=(1-np.exp(-dt/.04))*(target-q)/dt
                bounds=np.ones(12);bounds[NAMES.index(joint)]=5.5 if joint.endswith('4') else 3.2
                q[:]+=np.clip(velocity,-bounds,bounds)*dt
                m=JointState();m.name=NAMES[::-1];m.position=q[::-1].tolist();m.velocity=((q-old)/dt)[::-1].tolist();m.effort=[0.]*12;m.header.stamp=node.get_clock().now().to_msg();pubs['joint'].publish(m)
                m=Float64MultiArray();m.data=np.tile([.001,1.,30.,25.],12).tolist();pubs['health'].publish(m)
                m=Imu();m.orientation.w=1.
                if case=='body_motion':
                    yaw=.8*elapsed;m.orientation.w=float(np.cos(yaw/2));m.orientation.z=float(np.sin(yaw/2));m.angular_velocity.z=.8
                pubs['imu'].publish(m)
                if now>=next_joy and not (case=='joy_loss' and fault):
                    m=Joy();m.axes=[0.]*6;m.buttons=[0]*15
                    if 2.2<elapsed<2.4:m.buttons[6]=1
                    if 3<elapsed<3.3:m.buttons[6]=m.buttons[9]=1
                    if ready and case!='preparation' and .3<now-ready<.6:m.buttons[6]=1
                    if case=='B' and fault:m.buttons[1]=1
                    pubs['joy'].publish(m);next_joy=now+.04
            if proc.poll() is None:proc.send_signal(signal.SIGINT)
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            node.destroy_node();rclpy.shutdown()
    seq=json.loads((out/'sequence.json').read_text())
    if case=='outside_model':
        assert not commands and 'L1 outside model range' in logpath.read_text(),logpath.read_text()
        assert proc.returncode==2 and seq['status']=='aborted'
        converted=[]
    elif case=='preparation':
        assert commands and commands[0][0]-start>=3 and ready is not None
        assert proc.returncode==2 and seq['status']=='aborted' and not seq['completed_records']
        assert 'record_started' not in logpath.read_text()
        expected=Controller(joint,cfg,lo,hi,fast_mock=True)
        np.testing.assert_allclose(commands[-1][1],expected.prepared,atol=1e-6)
        converted=[]
    elif case in ('normal','body_motion'):
        assert commands and commands[0][0]-start>=3,logpath.read_text()
        assert proc.returncode==0 and seq['status']=='complete',logpath.read_text()[-5000:]
        from dataset import convert,check_dataset_use
        converted=[]
        for item in seq['groups']:
            assert item['status']=='complete'
            d=convert(out/item['directory'],allow_base_motion=case=='body_motion')
            assert d['source']=='mock_interface'
            if item['role']=='holdout':
                try:check_dataset_use(d,'fit')
                except ValueError:pass
                else:raise AssertionError('Holdout leaked into fitting')
            from replay_support import replay_inputs
            target_sim,_,_=replay_inputs(d)
            support=NAMES.index('R2' if joint.startswith('L') else 'L2')
            assert np.max(abs(target_sim[:,support]))==0
            converted.append(dict(directory=item['directory'],group=item['group'],role=item['role'],samples=len(d['time']),max_error=d['quality']['max_tracking_error_rad']))
        expected=Controller(joint,cfg,lo,hi,fast_mock=True)
        np.testing.assert_allclose(commands[-1][1],expected.prepared,atol=1e-6)
    else:
        assert commands and commands[0][0]-start>=3,logpath.read_text()
        assert proc.returncode==2 and seq['status']=='aborted',logpath.read_text()[-4000:]
        assert len(seq['completed_records'])==2 and all(x['status']=='planned' for x in seq['groups'][3:]),seq
        converted=[]
    result=dict(joint=joint,case=case,passed=True,status=seq['status'],reason=seq.get('reason'),records=converted,hardware_io=False)
    write_json(folder/(name+'_result.json'),result);print(json.dumps(result),flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--joint',choices=['L4','L6','R4','R6'],default='L4');p.add_argument('--cases',nargs='+',default=['normal','B','joy_loss','competing']);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    results=[run(a.output,a.joint,c) for c in a.cases]
    write_json(a.output/'result.json',dict(passed=True,hardware_io=False,results=results))
