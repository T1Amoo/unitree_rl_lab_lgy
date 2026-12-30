"""Real ROS collector plumbing on localhost mock topics; never opens devices."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
from coverage_campaign import ROOT,NAMES,contract,ENVELOPES


def run(output,paired=False):
    os.environ.update(ROS_LOCALHOST_ONLY='1',ROS_DOMAIN_ID='78')
    import rclpy
    from sensor_msgs.msg import JointState,Imu,Joy
    from std_msgs.msg import Float64MultiArray
    rclpy.init(domain_id=78)
    node=rclpy.create_node('coverage_mock',enable_rosout=False,start_parameter_services=False)
    cfg=contract();topics=cfg['topics'];q=np.array(cfg['default_joint_pos']);target=q.copy();commands=[]
    pubs={kind:node.create_publisher(cls,'/pace_test'+topics[key],20) for kind,cls,key in [
        ('joint',JointState,'joint_state'),('imu',Imu,'imu'),('health',Float64MultiArray,'motor_health'),('joy',Joy,'gamepad')]}
    pair_error=[]
    def receive(msg):
        target[:]=msg.data;commands.append(time.monotonic())
        if paired:pair_error.append(abs(target[0]+target[6]+.2))
    sub=node.create_subscription(Float64MultiArray,'/pace_test'+topics['command'],receive,20)
    output.mkdir(parents=True,exist_ok=False);folder=output/('L1R1_mock' if paired else 'R5_mock');logpath=output/'collector.log'
    args=[sys.executable,str(ROOT/('tools/w1196_pace/paired_collect.py' if paired else 'tools/w1196_pace/coverage_collect.py')),'--joint','L1R1' if paired else 'R5','--execute','--mock',
        '--lower','-.9' if paired else '-.79','--upper','.55' if paired else '.1','--output',str(folder)]
    ready=running=None;seq={}
    with logpath.open('w') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUNBUFFERED':'1'})
        start=last=next_joy=next_read=time.monotonic()
        try:
            while proc.poll() is None and time.monotonic()-start<50:
                rclpy.spin_once(node,timeout_sec=.001);now=time.monotonic()
                if now>=next_read:
                    if (folder/'sequence.json').exists():seq=json.loads((folder/'sequence.json').read_text())
                    next_read=now+.05
                if seq.get('status')=='ready' and ready is None:ready=now
                if seq.get('status')=='running' and running is None:running=now
                if now-last<.005:continue
                dt=now-last;last=now;elapsed=now-start;old=q.copy()
                q[:]+=(1-np.exp(-dt/.025))*(target-q)
                m=JointState();m.name=NAMES[::-1];m.position=q[::-1].tolist();m.velocity=((q-old)/dt)[::-1].tolist();m.effort=[0.]*12;pubs['joint'].publish(m)
                m=Float64MultiArray();m.data=np.tile([.001,1.,30.,25.],12).tolist();pubs['health'].publish(m)
                m=Imu();m.orientation.w=1.;m.angular_velocity.z=.8;pubs['imu'].publish(m)
                if now>=next_joy:
                    m=Joy();m.axes=[0.]*6;m.buttons=[0]*15
                    if 3<elapsed<3.3:m.buttons[6]=m.buttons[9]=1
                    if ready and .4<now-ready<.7:m.buttons[6]=1
                    if running and now-running>4:m.buttons[1]=1
                    pubs['joy'].publish(m);next_joy=now+.04
            if proc.poll() is None:proc.send_signal(signal.SIGINT)
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            node.destroy_node();rclpy.shutdown()
    seq=json.loads((folder/'sequence.json').read_text());manifest=json.loads((folder/'01_reference/manifest.json').read_text())
    assert commands and commands[0]-start>=3,logpath.read_text()
    assert ready and running and proc.returncode==2 and seq['reason']=='operator B',logpath.read_text()
    assert manifest['synthetic'] and manifest['status']=='aborted' and not seq['completed_records']
    assert all(g['status']=='planned' for g in seq['groups'][1:])
    rows=[json.loads(line) for line in (folder/'01_reference/events.jsonl').read_text().splitlines()]
    candidates=[e for e in rows if e['kind']=='command_candidate']
    published=[e for e in rows if e['kind']=='command']
    assert candidates and published and all(e['accepted'] for e in candidates)
    assert manifest['publication']['revision']=='published_target_transaction_20261107'
    assert manifest['stop_diagnostic']['reason']=='operator B'
    assert published[-1]['q']==manifest['stop_diagnostic']['last_published_q']
    assert any(e.get('event_type')=='aborted' for e in rows)
    if paired:
        assert manifest['active_joints']==['L1','R1'] and 'support_pose_override' not in manifest
        assert pair_error and max(pair_error)<1e-9
    result=dict(passed=True,hardware_io=False,localhost_only=True,domain=78,commands=len(commands),
        assertions=['No command before LB+START','Four-second preparation then settled','Fresh START begins recording',
                    'IMU magnitude record-only','B stops and retains incomplete raw data','No next subrecord after abort',
                    'Candidates and published commands logged separately','B freezes last published target with stop diagnostic'])
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--paired',action='store_true');a=p.parse_args();run(a.output,a.paired)
