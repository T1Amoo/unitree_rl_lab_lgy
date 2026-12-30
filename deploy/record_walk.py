"""Record the running walking stack; subscriptions only, no ports or motor commands."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

DEPLOY = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY/'rl_real_py'))
from rl_real_py.deployment_config import load_settings
from rl_real_py.hardware_adapter import joint_order, imu_to_body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEPLOY/'rl_real_py/configs/common.yaml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--duration', type=float, default=180., help='Seconds; 0 records until SIGINT')
    parser.add_argument('--condition', default='operator description pending')
    parser.add_argument('--external-policy', action='store_true',
                        help='Record another control stack; do not attribute data to common.yaml policy')
    args = parser.parse_args()
    if args.duration != 0 and not 5 <= args.duration <= 600:
        raise ValueError('Recording duration must be 0 (until stopped) or 5..600 seconds')
    cfg, run, root = load_settings(args.config)
    output = args.output or root/'data/w1196_walk'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output = output.resolve(); output.mkdir(parents=True, exist_ok=False)
    started, wall = time.monotonic(), time.time()
    package = None
    csv_before = {}
    if not args.external_policy:
        package = json.loads((run/'manifest.json').read_text())
        for relative, expected in package['files'].items():
            if hashlib.sha256((run/relative).read_bytes()).hexdigest() != expected:
                raise ValueError('Policy package changed: '+relative)
        csv_before = {p.name: p.stat().st_size for p in (run/'sim2real').glob('*.csv')}
    metadata = dict(format_version=1, status='recording', pid=os.getpid(),
        process_start_ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19],
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        started_monotonic=started, started_unix=wall, condition=args.condition,
        requested_duration_s=args.duration, policy_run=None if args.external_policy else str(run),
        checkpoint=None if package is None else package['iteration'],
        checkpoint_sha256=None if package is None else package['checkpoint_sha256'], package_manifest=package,
        external_policy=args.external_policy,
        policy_identity_status='external_unverified' if args.external_policy else 'configured_package_verified',
        configuration_role='topics_and_hardware_only' if args.external_policy else 'policy_and_interfaces',
        joint_names=cfg['joint_index_in_real'], topics=cfg['topics'],
        hardware=cfg['hardware'], control_publishers_created=False, motor_ports_opened=False,
        timestamp_basis='robot host monotonic receipt; ROS source stamps preserved where available',
        configuration_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())
    (output/'common.yaml').write_bytes(args.config.read_bytes())
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    rows = queue.Queue(maxsize=50000); writer_errors = []; dropped = 0
    counts = {}; first = {}; last = {}; gaps = {}; invalid = []

    def writer():
        try:
            with (output/'events.jsonl').open('x') as stream:
                for index, row in enumerate(iter(rows.get, None)):
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    if index % 200 == 0: stream.flush()
        except BaseException as error:
            writer_errors.append(repr(error))

    thread = threading.Thread(target=writer,daemon=True); thread.start()
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState, Imu, Joy
    from std_msgs.msg import Float64MultiArray, String
    rclpy.init()
    node = rclpy.create_node('w1196_walk_recorder',enable_rosout=False,start_parameter_services=False)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: stop.set())
    qos = QoSProfile(depth=200,reliability=ReliabilityPolicy.BEST_EFFORT)

    def receive(kind, message):
        nonlocal dropped
        t = time.monotonic()
        try:
            event = dict(kind=kind,t=t,elapsed=t-started)
            if hasattr(message,'header'):
                event['source_stamp_ns'] = message.header.stamp.sec*1000000000+message.header.stamp.nanosec
            if kind == 'joint':
                order = joint_order(message.name,metadata['joint_names'])
                event.update(names=metadata['joint_names'],q=[message.position[i] for i in order],
                    dq=[message.velocity[i] for i in order],effort=[message.effort[i] for i in order])
            elif kind == 'imu':
                raw_q=[message.orientation.w,message.orientation.x,message.orientation.y,message.orientation.z]
                raw_w=[message.angular_velocity.x,message.angular_velocity.y,message.angular_velocity.z]
                quaternion,omega=imu_to_body(raw_q,raw_w,cfg['hardware']['imu_to_body_wxyz'])
                event.update(quaternion=quaternion.tolist(),omega=omega.tolist(),raw_quaternion=raw_q,raw_omega=raw_w,
                    raw_acceleration=[message.linear_acceleration.x,message.linear_acceleration.y,message.linear_acceleration.z])
            elif kind == 'command': event['q'] = list(message.data)
            elif kind == 'health': event['values'] = list(message.data)
            elif kind == 'joint_feedback':
                stamp = message.joints.header.stamp
                order = joint_order(message.joints.name, metadata['joint_names'])
                event['source_stamp_ns'] = stamp.sec * 1000000000 + stamp.nanosec
                for field in ('age_seconds', 'generation', 'status', 'fault_mask', 'fault_events'):
                    cast = float if field == 'age_seconds' else int
                    event[field] = [cast(getattr(message, field)[i]) for i in order]
                for field in ('pending_bytes', 'backlog', 'frames', 'discarded_bytes', 'budget_hits', 'io_errors'):
                    cast = bool if field == 'backlog' else int
                    event[field] = [cast(v) for v in getattr(message, field)]
            elif kind == 'joy': event.update(axes=list(message.axes),buttons=list(message.buttons))
            else: event['text'] = message.data
            event['sequence'] = counts.get(kind,0)
            counts[kind] = counts.get(kind,0)+1
            if kind in last:gaps[kind]=max(gaps.get(kind,0.),t-last[kind])
            first.setdefault(kind,t);last[kind]=t
            try: rows.put_nowait(event)
            except queue.Full:dropped+=1
        except Exception as error:
            if len(invalid)<50:invalid.append(dict(kind=kind,t=t,error=repr(error)))

    subscriptions = [node.create_subscription(typ,cfg['topics'][topic],lambda m,k=kind:receive(k,m),qos)
        for kind,typ,topic in [('joint',JointState,'joint_state'),('imu',Imu,'imu'),
            ('command',Float64MultiArray,'command'),('health',Float64MultiArray,'motor_health'),
            ('joy',Joy,'gamepad'),('warning',String,'motor_warn')]]
    if not args.external_policy and cfg.get('controller') == 'walk_only':
        from armcontrol.msg import JointFeedback
        subscriptions.append(node.create_subscription(
            JointFeedback, cfg['topics']['joint_state'] + '/feedback',
            lambda m: receive('joint_feedback', m), qos))
    print(f'[record-only] READY {output}; {args.duration:g}s; does not enable or move motors',flush=True)
    try:
        while not stop.is_set() and (args.duration == 0 or time.monotonic()-started < args.duration):
            if writer_errors:raise RuntimeError(writer_errors)
            rclpy.spin_once(node,timeout_sec=.05)
    finally:
        node.destroy_node();rclpy.shutdown()
        rows.put(None,timeout=2);thread.join(timeout=10)
        metadata.update(status='complete' if not writer_errors and not thread.is_alive() else 'failed',
            ended_monotonic=time.monotonic(),duration_s=time.monotonic()-started,
            counts=counts,max_receive_gap_s=gaps,
            rates_hz={k:(n-1)/(last[k]-first[k]) if n>1 else 0. for k,n in counts.items()},
            dropped_by_writer_queue=dropped,invalid_messages=invalid,writer_errors=writer_errors)
        snapshots=[];folder=output/'policy_csv';folder.mkdir()
        for path in ([] if args.external_policy else sorted((run/'sim2real').glob('*.csv'))):
            size=path.stat().st_size
            if path.name not in csv_before or size != csv_before[path.name]:
                with path.open('rb') as stream:blob=stream.read(size)
                blob=blob[:blob.rfind(b'\n')+1]  # never include a partially written row
                (folder/path.name).write_bytes(blob)
                snapshots.append(dict(file=path.name,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),
                    source=str(path),source_size_after=path.stat().st_size))
        metadata['policy_csv_snapshots']=snapshots
        metadata['events_sha256']=hashlib.sha256((output/'events.jsonl').read_bytes()).hexdigest()
        (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__':main()
