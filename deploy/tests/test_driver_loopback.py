"""Run the compiled driver against two PTYs only. Never opens robot devices."""
from pathlib import Path
import array
import fcntl
import os
import pty
import select
import signal
import struct
import subprocess
import termios
import threading
import time

import numpy as np
import pytest
import rclpy
from armcontrol.msg import JointFeedback
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / 'deploy/control_ws/install/armcontrol/lib/armcontrol/arm_control_node'
SEND = struct.Struct('<2sBBIIBIBBBB8sB')
RX = struct.Struct('<BBBI8sB')
IDS = [1, 2, 3, 4, 6, 7]
SIGNS = np.array([1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1])


@pytest.mark.parametrize('feedback_only', [False, True])
def test_driver_commands_feedback_and_warning_ids_use_twelve_real_motors(tmp_path, monkeypatch, record_property, feedback_only):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    peers, handles, stop = [], [], threading.Event()
    commands = [{}, {}]
    non_query_packets = []
    pause_left = threading.Event()
    right_transmitted = threading.Event()
    startup_probe = []
    failures = []
    paths = []
    for side in range(2):
        master, slave = pty.openpty()
        paths.append(os.ttyname(slave))
        assert paths[-1].startswith('/dev/pts/')
        handles.extend([master, slave])

        def firmware(fd=master, leg=side):
            buf = bytearray()
            try:
                while not stop.is_set():
                    if not select.select([fd], [], [], .1)[0]: continue
                    buf.extend(os.read(fd, 4096))
                    while len(buf) >= SEND.size:
                        packet = bytes(buf[:SEND.size]); del buf[:SEND.size]
                        header, _, _, _, _, _, can_id, _, _, _, _, data, _ = SEND.unpack(packet)
                        assert header == b'\x55\xaa'
                        if leg == 1:
                            right_transmitted.set()
                        if can_id != 0x7ff:
                            non_query_packets.append((leg, can_id, data))
                        slave_id = data[0] if can_id == 0x7ff else can_id
                        if slave_id not in IDS: continue
                        index = IDS.index(slave_id)
                        if can_id != 0x7ff and data[-1] not in (0xfc, 0xfd, 0xfe, 0xfb):
                            commands[leg][slave_id] = int.from_bytes(data[:2], 'big') / 65535 * 25 - 12.5
                        if leg == 0 and pause_left.is_set():
                            continue  # Drop only the reply, not the outgoing MIT command.
                        q = int((.1 * (index + 1) + 12.5) / 25 * 65535)
                        v = int((.2 + 45) / 90 * 4095)
                        effort = int((3. + 30) / 60 * 4095)
                        feedback = bytes([0x10 | slave_id, q >> 8, q & 255, v >> 4,
                                          (v & 15) << 4 | effort >> 8, effort & 255, 25, 26])
                        reply = RX.pack(0xaa, 0x11, 8, slave_id + 16, feedback, 0x55)
                        os.write(fd, reply)
                        if leg == 0 and slave_id == 1 and data == b'\xff'*7 + b'\xfc' and not startup_probe:
                            # During the first left enable delay the node hasn't written
                            # to the right port yet. It must still drain a burst there.
                            count = 24
                            injected = time.monotonic()
                            assert os.write(handles[2], reply * count) == len(reply) * count
                            time.sleep(.004)  # let the PTY line discipline enqueue the bytes
                            queued = array.array('i', [0])
                            end = time.monotonic() + .15
                            while time.monotonic() < end:
                                fcntl.ioctl(handles[3], termios.FIONREAD, queued)
                                if not queued[0] or right_transmitted.is_set():
                                    break
                                time.sleep(.001)
                            startup_probe.append((queued[0], right_transmitted.is_set(),
                                                  (time.monotonic()-injected) * 1000))
            except Exception as error:
                failures.append(error)
        peer = threading.Thread(target=firmware)
        peers.append(peer); peer.start()

    domain = int(os.environ.get('W1196_TEST_ROS_DOMAIN', '213'))
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1')
    log = (tmp_path / 'driver.log').open('w+')
    # The driver sees only the PTY paths created above, including during enable.
    proc = subprocess.Popen([str(DRIVER), '--ros-args',
        '-p', f'feedback_only:={str(feedback_only).lower()}',
        '-p', f'left_arm_device:={paths[0]}', '-p', f'right_arm_device:={paths[1]}'], env=env,
        stdout=log, stderr=subprocess.STDOUT)
    context = rclpy.Context()
    context.init(domain_id=domain)
    node = rclpy.create_node('offline_driver_loopback', context=context)
    from rclpy.executors import SingleThreadedExecutor
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    states, health, warnings, feedback = [], [], [], []
    subscriptions = [
        node.create_subscription(JointState, '/left_joint_states', states.append, 10),
        node.create_subscription(Float64MultiArray, '/sysid_motor_health', health.append, 10),
        node.create_subscription(String, '/motor_warn', warnings.append, 10),
        node.create_subscription(JointFeedback, '/left_joint_states/feedback', feedback.append, 10),
    ]
    publisher = node.create_publisher(Float64MultiArray, '/dog_joint_pos', 1)
    try:
        end = time.monotonic() + 8
        expected = np.tile(np.arange(1, 7) * .1, 2) * SIGNS
        while time.monotonic() < end and proc.poll() is None:
            executor.spin_once(timeout_sec=.1)
            if (states and health and feedback and min(feedback[-1].generation) > 0
                    and max(feedback[-1].age_seconds) < .04 and len(health[-1].data) == 48
                    and np.all(np.asarray(health[-1].data).reshape(12, 4)[:, 0] < .2)
                    and np.allclose(states[-1].position, expected, atol=.001)):
                break
        assert proc.poll() is None and states, f'Driver failed or no virtual feedback: {failures}'
        assert states[-1].name == [f"{side}{i}" for side in "LR" for i in range(1, 7)]
        np.testing.assert_allclose(states[-1].position, np.tile(np.arange(1, 7) * .1, 2) * SIGNS, atol=.001)
        np.testing.assert_allclose(states[-1].velocity, .2 * SIGNS, atol=.03)
        np.testing.assert_allclose(states[-1].effort, 3 * SIGNS, atol=.03)
        assert feedback and tuple(feedback[-1].status) == (1,) * 12
        assert not any(feedback[-1].backlog)
        same_frame = {s.header.stamp.sec * 10**9 + s.header.stamp.nanosec: s for s in states}
        matched = [f for f in feedback if f.joints.header.stamp.sec * 10**9 + f.joints.header.stamp.nanosec in same_frame]
        assert matched, 'Native joint message and feedback packet must identify the same snapshot'
        frame = matched[-1].joints
        assert frame == same_frame[frame.header.stamp.sec * 10**9 + frame.header.stamp.nanosec]
        target = np.arange(1, 13) * .02
        message = Float64MultiArray(data=target.tolist())
        if not feedback_only:
            assert len(startup_probe) == 1 and startup_probe[0][:2] == (0, False), 'right RX waited for a right TX'
            record_property('right_empty_observed_ms_after_burst', round(startup_probe[0][2], 2))
            assert feedback[-1].generation[6] >= 24
        next_command = time.monotonic()
        def pump():
            nonlocal next_command
            now = time.monotonic()
            if now >= next_command:
                publisher.publish(message)
                next_command = now + .005
            executor.spin_once(timeout_sec=.005)

        pause_left.set()
        end = time.monotonic() + 2
        while time.monotonic() < end:
            pump()
            if min(feedback[-1].age_seconds[:6]) > .09 and max(feedback[-1].age_seconds[6:]) < .02:
                break
        frozen = feedback[-1]
        assert min(frozen.age_seconds[:6]) > .09 and max(frozen.age_seconds[6:]) < .02
        record_property('paused_left_minimum_age_ms', round(1000 * min(frozen.age_seconds[:6]), 2))
        record_property('healthy_right_maximum_age_ms', round(1000 * max(frozen.age_seconds[6:]), 2))
        end = time.monotonic() + 1
        while not all(feedback[-1].generation[6:] > frozen.generation[6:]) and time.monotonic() < end:
            pump()
        np.testing.assert_array_equal(feedback[-1].generation[:6], frozen.generation[:6])
        assert all(feedback[-1].generation[6:] > frozen.generation[6:])
        if not feedback_only:
            sent_while_frozen = [commands[side][motor] for side in (0, 1) for motor in IDS]
            np.testing.assert_allclose(sent_while_frozen, target * SIGNS, atol=.001)
        pause_left.clear()
        end = time.monotonic() + 2
        while time.monotonic() < end:
            pump()
            if all(feedback[-1].generation[:6] > frozen.generation[:6]) and max(feedback[-1].age_seconds) < .04:
                break
        assert all(feedback[-1].generation[:6] > frozen.generation[:6])
        assert max(feedback[-1].age_seconds) < .04
        if feedback_only:
            end = time.monotonic() + .5
            while time.monotonic() < end:
                publisher.publish(message)
                executor.spin_once(timeout_sec=.02)
            assert not non_query_packets, 'Read-only driver transmitted enable or control packets'
            assert not any(commands)
            assert health and len(health[-1].data) == 48
            return
        end = time.monotonic() + 3
        while time.monotonic() < end and not all(len(c) == 6 for c in commands):
            publisher.publish(message)
            executor.spin_once(timeout_sec=.1)
        sent = np.array([commands[side][slave] for side in (0, 1) for slave in IDS])
        np.testing.assert_allclose(sent, target * SIGNS, atol=.001)
        previous = [dict(c) for c in commands]
        invalid = target.copy(); invalid[11] = float('nan')
        publisher.publish(Float64MultiArray(data=invalid.tolist()))
        until = time.monotonic() + .15
        while time.monotonic() < until: executor.spin_once(timeout_sec=.02)
        assert commands == previous
        assert health and len(health[-1].data) == 48
        assert all(np.array(health[-1].data).reshape(12, 4)[:, 1] == 1)
        import json
        assert all(len(json.loads(w.data)['errors']) <= 6 for w in warnings)
        assert not failures
    finally:
        proc.send_signal(signal.SIGINT)
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        stop.set()
        for peer in peers: peer.join()
        for handle in handles: os.close(handle)
        executor.shutdown(); node.destroy_node(); context.shutdown()
        log.close()
    assert proc.returncode == 0, 'Driver thread did not stop cleanly'
