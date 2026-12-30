"""Offline model checks, or bounded read-only hardware/ONNX verification.

The hardware mode runs a driver compiled with feedback_only, never enables
motors, never publishes position targets, and stops its own child processes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

DEPLOY = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY/'rl_real_py'))
from rl_real_py.deployment_config import load_settings, check_multi_pd
from rl_real_py.hardware_adapter import imu_to_body
from rl_real_py.joint_feedback import JointFeedbackFrame
from rl_real_py.policy_runtime import Policy, gravity_from_quat


def model_check(cfg, run, root):
    manifest = json.loads((run/'manifest.json').read_text())
    for rel, expected in manifest['files'].items():
        if hashlib.sha256((run/rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Model package mismatch: {rel}')
    check_multi_pd(cfg)
    policy = Policy(cfg, run, root)
    fixture_path = run/'validation/policy_parity.npz'
    metadata_path = run/'validation/policy_parity.json'
    if fixture_path.exists() and metadata_path.exists():
        for path in (fixture_path, metadata_path):
            if str(path.relative_to(run)) not in manifest['files']:
                raise ValueError('Parity fixtures must be included in the package hash manifest')
        metadata = json.loads(metadata_path.read_text())
        if (metadata['checkpoint_sha256'] != manifest['checkpoint_sha256']
                or metadata['iteration'] != manifest['iteration']
                or metadata['real_joint_names'] != policy.real_joint_names):
            raise ValueError('Parity fixture checkpoint or hardware joint order mismatch')
    elif manifest['iteration'] == 25600 and run.name == 'w1196_walk_v2_25600':
        fixture_path = DEPLOY/'tests/data/v2_25600_parity.npz'
    else:
        raise ValueError('This checkpoint needs its own exported policy parity fixtures')
    fixtures = np.load(fixture_path, allow_pickle=False)
    actual = np.stack([policy._infer(x) for x in fixtures['observations']])
    np.testing.assert_allclose(actual, fixtures['actions'], rtol=2e-4, atol=2e-5)
    targets = np.stack([policy._target_from_action(action) for action in actual])
    np.testing.assert_allclose(targets, fixtures['targets'], rtol=2e-4, atol=2e-5)
    durations = []
    for i in range(1100):
        start = time.perf_counter()
        policy._infer(fixtures['observations'][i % len(actual)])
        if i >= 100: durations.append((time.perf_counter()-start)*1000)
    policy.reset()
    return policy, {'checkpoint_iteration': manifest['iteration'],
        'checkpoint_sha256': manifest['checkpoint_sha256'], 'package_hashes_match': True,
        'parity_samples': len(actual), 'max_action_error': float(np.max(np.abs(actual-fixtures['actions']))),
        'max_target_error_rad': float(np.max(np.abs(targets-fixtures['targets']))),
        'input_shape': [1, policy.input_dim], 'output_shape': [1, 12],
        'pace_parameters_sha256': policy.deploy.get('pace_parameters_sha256'),
        'hardware_artificial_delay_steps': 0,
        'hardware_friction_or_inertia_compensation': False,
        'inference_ms': {k: float(v) for k, v in zip(('p50','p95','p99','max'),
                            [*np.percentile(durations,[50,95,99]),max(durations)])},
        'policy_period_ms': policy.step_dt*1000,
        'mean_inference_within_period': float(np.mean(durations)) < policy.step_dt*1000}


def feedback_check(cfg, policy, output, duration):
    import rclpy
    from armcontrol.msg import JointFeedback
    from sensor_msgs.msg import Imu, Joy
    from std_msgs.msg import Float64MultiArray
    hardware, topics = cfg['hardware'], cfg['topics']
    if hardware['transport'] != 'SERIAL':
        raise ValueError('This robot verification is configured for the observed serial hardware')
    for device in (hardware['left_device'], hardware['right_device'], hardware['imu_port']):
        if not os.access(device, os.R_OK | os.W_OK):
            raise PermissionError(device)
        used = subprocess.run(['fuser', device], capture_output=True)
        if used.returncode == 0:
            raise RuntimeError(f'Device already in use: {device}')
    driver = DEPLOY/'control_ws/install/armcontrol/lib/armcontrol/arm_control_node'
    binary = driver.read_bytes()
    if (b'Feedback only: status queries; no enable and no command subscription' not in binary
            or b'JointFeedback/v1' not in binary or b'SerialRX/async-v1' not in binary):
        raise ValueError('Rebuild the serial driver with independent RX and matched joint feedback')
    commands = [
        ('motors_readonly', [str(driver), '--ros-args', '-p', 'feedback_only:=true',
         '-p', 'expected_transport:=SERIAL', '-p', f'left_arm_device:={hardware["left_device"]}',
         '-p', f'right_arm_device:={hardware["right_device"]}',
         '-p', f'motor_config_file:={DEPLOY/"control_ws/src/armcontrol/config/motors.yaml"}',
         '-r', f'/left_joint_states/feedback:={topics["joint_state"]}/feedback',
         '-r', f'/sysid_motor_health:={topics["motor_health"]}']),
        ('imu_readonly', [sys.executable, '-c', 'from wit_ros2_imu.wit_ros2_imu import main; main()',
         '--ros-args', '-p', f'port:={hardware["imu_port"]}', '-p', f'baud:={hardware["imu_baud"]}',
         '-r', f'/imu:={topics["imu"]}']),
        ('gamepad', ['/opt/ros/humble/lib/joy/game_controller_node','--ros-args',
         '-p','autorepeat_rate:=20.0','-r',f'joy:={topics["gamepad"]}']),
    ]
    children, handles, traces = [], [], []
    rclpy.init()
    node = rclpy.create_node('w1196_readonly_validation')
    counts = {k: [] for k in ('joint','imu','health','joy')}
    latest, invalid = {}, []
    guards = cfg['walk_validation']
    previous = None
    degraded_count, degraded = 0, []
    def receive(kind, msg):
        now = time.monotonic()
        counts[kind].append(now)
        try:
            if kind == 'joint':
                latest[kind] = JointFeedbackFrame.from_message(
                    msg, policy.real_joint_names, node.get_clock().now().nanoseconds, now)
            elif kind == 'imu':
                q,w = imu_to_body([msg.orientation.w,msg.orientation.x,msg.orientation.y,msg.orientation.z],
                    [msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z],hardware['imu_to_body_wxyz'])
                latest[kind] = (now,q,w)
            elif kind == 'health':
                values = np.asarray(msg.data).reshape(12,4)
                if not np.isfinite(values).all():raise ValueError('Nonfinite motor health')
                latest[kind] = (now,values)
            else:
                if len(msg.axes)!=6 or len(msg.buttons)<15:raise ValueError('Unexpected SDL gamepad shape')
                latest[kind] = (now,list(msg.axes),list(msg.buttons))
        except (ValueError,IndexError) as e:
            latest.pop(kind, None)
            invalid.append({'kind':kind,'reason':str(e)})
    subscriptions = [node.create_subscription(typ,topic,lambda msg,k=kind:receive(k,msg),1 if kind == 'joint' else 10)
        for kind,typ,topic in [('joint',JointFeedback,topics['joint_state']+'/feedback'),('imu',Imu,topics['imu']),
                              ('health',Float64MultiArray,topics['motor_health']),('joy',Joy,topics['gamepad'])]]
    started = time.monotonic()
    next_inference = started
    result = None
    try:
        for name,cmd in commands:
            handle=(output/(name+'.log')).open('w');handles.append(handle)
            children.append(subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=handle,
                stderr=subprocess.STDOUT,start_new_session=True))
        while time.monotonic()-started < duration:
            if any(p.poll() is not None for p in children):
                raise RuntimeError('Sensor/driver process exited; inspect child logs')
            rclpy.spin_once(node,timeout_sec=.005)
            now=time.monotonic()
            if now < next_inference:continue
            next_inference=now+policy.step_dt
            frame = latest.get('joint')
            if frame is None:
                reason = 'missing JointFeedback'
            else:
                reason = frame.feedback_error(previous, now, guards, require_enabled=False)
                previous = frame
            if 'imu' not in latest or now-latest['imu'][0] > guards['feedback_timeout']:
                reason = reason or 'missing or stale IMU'
            if reason:
                if traces:
                    degraded_count += 1
                    if len(degraded) < 20:
                        degraded.append({'time':now-started, 'reason':reason,
                            'joint_stamp_ns':frame.stamp_ns if frame is not None else None,
                            'oldest_joint_s':frame.oldest_age(now) if frame is not None else None,
                            'joint_skew_s':float(np.ptp(frame.age)) if frame is not None else None})
                continue
            policy.obs_raw[:3]=latest['imu'][2]
            policy.obs_raw[3:7]=latest['imu'][1]
            policy.obs_raw[7:19]=frame.position
            policy.obs_raw[19:31]=frame.velocity
            t0=time.perf_counter()
            x=policy.observation()
            raw=policy._infer(x)
            target=policy._target_from_action(raw)
            if not np.isfinite(target).all():raise ValueError('Nonfinite shadow inference')
            policy.policy_step+=1
            traces.append({'time':now-started,'q':frame.position.tolist(),
                'dq':frame.velocity.tolist(),'quaternion':latest['imu'][1].tolist(),
                'omega':latest['imu'][2].tolist(),'projected_gravity':gravity_from_quat(latest['imu'][1]).tolist(),
                'health':latest['health'][1].tolist() if 'health' in latest else None,
                'joint_stamp_ns':frame.stamp_ns, 'joint_delivery_s':frame.delivery_delay,
                'joint_age_at_use_s':now-frame.received_at+frame.delivery_delay,
                'oldest_joint_s':frame.oldest_age(now), 'joint_skew_s':float(np.ptp(frame.age)),
                'joint_generation':frame.generation.tolist(), 'joint_status':frame.status.tolist(),
                'pending_bytes':list(map(int, frame.pending_bytes)), 'raw_action':raw.tolist(),
                'target_not_published':target.tolist(),'pipeline_ms':(time.perf_counter()-t0)*1000})
        now=time.monotonic()
        result={'duration_s':now-started,'mode':'feedback_only; no enable; no position publisher',
                'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'message_counts':{k:len(v) for k,v in counts.items()},
                'message_rates_hz':{k:(len(v)-1)/(v[-1]-v[0]) if len(v)>1 else 0 for k,v in counts.items()},
                'invalid_messages':invalid[:20], 'shadow_inference_frames':len(traces),
                'degraded_after_ready_frames':degraded_count, 'first_degraded_frames':degraded,
                'command_publishers':node.count_publishers(topics['command']),
                'command_subscribers':node.count_subscribers(topics['command']),
                'child_pids':[p.pid for p in children]}
        if traces:
            tail=traces[-min(len(traces),250):]
            result.update(last_joint_q=traces[-1]['q'],last_motor_health=traces[-1]['health'],
                last_projected_gravity=traces[-1]['projected_gravity'],
                max_feedback_age_s=max(x['oldest_joint_s'] for x in traces),
                pipeline_p99_ms=float(np.percentile([x['pipeline_ms'] for x in tail],99)))
        if 'health' in latest:result['last_health_even_without_shadow']=latest['health'][1].tolist()
        if 'joy' in latest:result['last_gamepad']={'axes':latest['joy'][1],'buttons':latest['joy'][2]}
        result['read_only_chain_pass']=bool(len(traces)>100 and all(len(counts[k])>10 for k in ('joint','imu','joy'))
            and not any(v['kind'] != 'health' for v in invalid) and not degraded_count
            and result['command_publishers']==0 and result['command_subscribers']==0)
        return result
    finally:
        for p in reversed(children):
            if p.poll() is None:p.send_signal(signal.SIGINT)
        for p in children:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for f in handles:f.close()
        if result is not None:
            result['child_exit_codes']=[p.returncode for p in children]
            result['read_only_chain_pass'] &= all(p.returncode == 0 for p in children)
        (output/'shadow_trace.json').write_text(json.dumps(traces,indent=2)+'\n')
        node.destroy_node();rclpy.shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEPLOY/'rl_real_py/configs/common.yaml')
    parser.add_argument('--feedback-only',action='store_true')
    parser.add_argument('--duration',type=float,default=15)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 5<=args.duration<=60:raise ValueError('Use a bounded 5..60 second observation')
    args.output.mkdir(parents=True,exist_ok=False)
    cfg,run,root=load_settings(args.config)
    policy,report=model_check(cfg,run,root)
    report['physical_gait_test_performed']=False
    if args.feedback_only:report['hardware']=feedback_check(cfg,policy,args.output,args.duration)
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if args.feedback_only and not report['hardware']['read_only_chain_pass']:raise SystemExit(2)


if __name__=='__main__':main()
