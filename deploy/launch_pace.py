"""PACE hardware launcher: default offline preflight; --observe attaches; --execute enables."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
from terminal_launch import check_terminal,node_shell,start_tmux,attach_tmux

DEPLOY=Path(__file__).resolve().parent
ROOT=DEPLOY.parent
sys.path.insert(0,str(ROOT/'tools/w1196_pace'))
from protocol import contract,add_pose_args,add_chirp_args,chirp_from_args,support_selection
from sequence import SEQUENCE_NAMES,plan_for


def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_chirp_args(p)
    add_pose_args(p)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--observe',action='store_true')
    mode.add_argument('--check-only',action='store_true')
    p.add_argument('--observe-seconds',type=float,default=5)
    p.add_argument('--lower',type=float);p.add_argument('--upper',type=float)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume-source',type=Path)
    p.add_argument('--sequence',choices=(*SEQUENCE_NAMES,'highspeed_retest','coverage_v8','paired_hips','r1_supplement'),help='Prepared identification sequence')
    a=p.parse_args();spec=chirp_from_args(a)
    import os as _hardware_env
    if (a.execute or a.observe) and (_hardware_env.environ.get("ROBOT_HARDWARE_CONFIGURED") != "1" or not _hardware_env.environ.get("ROS_DOMAIN_ID", "").isdecimal()):
        raise SystemExit("Configure and review the local hardware bindings before enabling physical operation.")
    campaign=a.sequence=='coverage_v8'
    supplement=a.sequence=='r1_supplement'
    if supplement and a.joint!='R1':p.error('r1_supplement requires --joint R1')
    paired=a.sequence=='paired_hips'
    if paired and a.joint!='L1':p.error('Paired hips use --joint L1 as the left reference')
    if a.resume_source is not None and not (campaign or paired):p.error('--resume-source requires coverage_v8 or paired_hips')
    if campaign or paired or supplement:
        from coverage_campaign import contract as campaign_contract
        cfg=campaign_contract()
    else:cfg=contract()
    highspeed=a.sequence in ('highspeed_retest','coverage_v8','paired_hips','r1_supplement')
    if highspeed:
        if supplement:
            from r1_supplement import load_plan,check_window,verify_readiness
        elif paired:
            from paired_hips import load_plan,check_window,verify_readiness
        elif campaign:
            from coverage_campaign import load_plan,check_window,verify_readiness
        else:
            from highspeed import load_plan,check_window
            from highspeed_collect import verify_readiness
        selected_plan,highspeed_steps=load_plan('L1R1' if paired else a.joint)
        expected=0 if paired else selected_plan['support_degrees']['left_tests' if a.joint.startswith('L') else 'right_tests'] if campaign else (-90 if a.joint.startswith('L') else 90)
        if paired and (a.support_l2_deg or a.support_r2_deg):p.error('Paired hips require both joint 2 defaults at zero')
        if a.support_l2_deg or a.support_r2_deg:
            if (a.support_r2_deg if a.joint.startswith('L') else a.support_l2_deg)!=expected:
                p.error('Requested support angle differs from the selected plan')
        a.support_r2_deg=expected if a.joint.startswith('L') else 0
        a.support_l2_deg=expected if a.joint.startswith('R') else 0
    try:support_selection(a.joint,a.pose,a.support_l2_deg,a.support_r2_deg)
    except ValueError as e:p.error(str(e))
    if a.sequence and (a.pose!='training' or a.observe):p.error('Sequence requires training pose and check-only/execute mode')
    run=lambda cmd:subprocess.run([str(x) for x in cmd],check=True)
    collector=ROOT/('tools/w1196_pace/r1_supplement_collect.py' if supplement else 'tools/w1196_pace/paired_collect.py' if paired else 'tools/w1196_pace/coverage_collect.py' if campaign else 'tools/w1196_pace/highspeed_collect.py' if highspeed else 'tools/w1196_pace/collect.py')
    common=[sys.executable,collector,'--joint','L1R1' if paired else a.joint]
    if a.resume_source is not None:common+=['--resume-source',str(a.resume_source)]
    if not highspeed:
        common+=['--pose',a.pose]
        if a.support_l2_deg:common+=['--support-l2-deg',str(a.support_l2_deg)]
        if a.support_r2_deg:common+=['--support-r2-deg',str(a.support_r2_deg)]
        if a.sequence:common+=['--sequence',a.sequence]
        for k in ('amplitude','f0','f1','duration','before','after','taper'):common += ['--'+k,str(getattr(a,k))]
    if not a.execute and not a.observe:
        run([*common,'--check-only'])
        run([sys.executable,DEPLOY/'launch_real.py','--check-only'])
        print('PACE offline preflight PASS. No devices opened or motors enabled.');return
    if a.output is None:p.error('--output required')
    output=a.output.resolve()
    if output.exists():raise FileExistsError(output)
    if a.observe:
        run([*common,'--output',output,'--observe-seconds',a.observe_seconds]);return
    if a.lower is None or a.upper is None:p.error('--execute requires the inspected --lower/--upper window')
    if not (math.isfinite(a.lower) and math.isfinite(a.upper)
            and a.lower < a.upper and a.upper-a.lower >= 2*spec.amplitude):
        raise ValueError('Clearance window must contain the proposed chirp')
    if highspeed:
        check_window(highspeed_steps,a.lower,a.upper);verify_readiness()
        if (campaign or paired) and a.resume_source is not None:
            if paired:from paired_hips import Controller,resume_controller
            else:from coverage_campaign import Controller,resume_controller
            # Validate existing data before any driver can enable motors.
            resume_controller(Controller('L1R1' if paired else a.joint,cfg,a.lower,a.upper),a.resume_source)
    elif a.pose=='training':spec.check_window(cfg['default_joint_pos'],a.lower,a.upper)
    if a.sequence and not highspeed:
        for _,_,item in plan_for(a.sequence,a.joint):item.check_window(cfg['default_joint_pos'],a.lower,a.upper)
    hardware=cfg['hardware'];topics=cfg['topics']
    if hardware['transport']!='SERIAL':raise ValueError('This launcher targets the reviewed SERIAL robot')
    for key in ('left_device','right_device','imu_port'):
        device=hardware[key]
        if not os.access(device,os.R_OK|os.W_OK):raise PermissionError(device)
        used=subprocess.run(['fuser',device],capture_output=True)
        if used.returncode!=1:raise RuntimeError(f'{device} occupied or fuser failed; support robot and close walking stack first')
    check_terminal('tmux',DEPLOY/'pace_runtime','w1196_pace')
    run([sys.executable,DEPLOY/'launch_real.py','--check-only'])
    run([sys.executable,DEPLOY/'sync_pd.py'])
    driver=DEPLOY/'control_ws/install/armcontrol/lib/armcontrol/arm_control_node'
    jobs=[('PACE Gamepad',['/opt/ros/humble/lib/joy/game_controller_node','--ros-args','-p','autorepeat_rate:=20.0','-r','joy:='+topics['gamepad']]),
          ('PACE IMU',[sys.executable,'-c','from wit_ros2_imu.wit_ros2_imu import main; main()',
                       '--ros-args','-p','port:='+hardware['imu_port'],'-p','baud:='+str(hardware['imu_baud'])]),
          ('PACE motors',[driver,'--ros-args','-p','expected_transport:=SERIAL',
                          '-p','left_arm_device:='+hardware['left_device'],'-p','right_arm_device:='+hardware['right_device'],
                          '-p','motor_config_file:='+str(DEPLOY/'control_ws/src/armcontrol/config/motors.yaml')]),
          ('PACE collector',[*common,'--execute','--lower',a.lower,'--upper',a.upper,'--output',output])]
    shells=[(title,node_shell(DEPLOY,sys.executable,title,cmd,runtime_name='pace_runtime')) for title,cmd in jobs]
    print('Starting hardware: motors will be enabled. Support the suspended robot. '
          +('LB+START prepares ALL joints in 4 seconds; release, then START runs this joint sequence. '
            if highspeed else 'LB+START slowly prepares ALL joints; release, then START alone when ready for ONE chirp. '
            if a.pose=='training' else 'START alone triggers ONE chirp. ')+'B aborts.',flush=True)
    start_tmux(shells,DEPLOY/'pace_runtime',ROOT,session='w1196_pace')
    print('Reconnect: tmux attach -t w1196_pace. Close after supporting robot: ./deploy/stop_pace.sh',flush=True)
    if sys.stdin.isatty():attach_tmux('w1196_pace')


if __name__=='__main__':main()
