"""Exercise USB loss without opening hardware or creating a ROS node."""
from collections import deque
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'imu_ws/src/wit_ros2_imu'))
from wit_ros2_imu import wit_ros2_imu as imu


def frame(kind, value, bad=False):
    data = bytes([0x55, kind]) + struct.pack('<4h', value, 0, 0, 0)
    return data + bytes([(sum(data) + int(bad)) & 255])


class Stop:
    def __init__(self, stop_on_retry=False):
        self.stopped = False
        self.waits = []
        self.stop_on_retry = stop_on_retry

    def is_set(self):
        return self.stopped

    def wait(self, duration):
        self.waits.append(duration)
        assert len(self.waits) < 30, 'driver failed to terminate'
        if self.stop_on_retry and duration == .5:
            self.stopped = True
        return self.stopped


class Port:
    def __init__(self, chunks, stop, failure_site):
        self.chunks = deque(chunks)
        self.stop = stop
        self.failure_site = failure_site
        self.closed = False

    def inWaiting(self):
        if not self.chunks:
            self.stop.stopped = True
            return 0
        if isinstance(self.chunks[0], Exception):
            if self.failure_site == 'inWaiting':
                raise self.chunks.popleft()
            return 11
        # Deliberately overreport availability to exercise short reads.
        return len(self.chunks[0]) + 3

    def read(self, size):
        chunk = self.chunks.popleft()
        if isinstance(chunk, Exception):
            raise chunk
        return chunk

    def close(self):
        self.closed = True


@pytest.mark.parametrize('failure_site', ['inWaiting', 'read'])
def test_reconnect_discards_partial_and_stale_frames(monkeypatch, failure_site):
    stop = Stop()
    old = b''.join(frame(kind, 100) for kind in [0x51, 0x52, 0x53])
    first = Port([old + bytes([0x55, 0x52]), OSError('USB unplugged')], stop, failure_site)
    second = Port([
        frame(0x53, 200),
        frame(0x51, 300) + frame(0x52, 999, bad=True) + frame(0x53, 200),
        frame(0x52, 400) + frame(0x53, 200),
    ], stop, failure_site)
    connections = deque([OSError('device not yet present'), first, second])
    opens, samples, warnings = [], [], []

    def open_port(**kwargs):
        opens.append(kwargs)
        connection = connections.popleft()
        if isinstance(connection, Exception):
            raise connection
        return connection

    def publish():
        samples.append((list(imu.acceleration), list(imu.angularVelocity), list(imu.angle_degree)))

    logger = SimpleNamespace(info=lambda _: None, warning=warnings.append)
    node = SimpleNamespace(baud=115200, stop_event=stop, get_logger=lambda: logger, imu_data=publish)
    monkeypatch.setattr(imu.serial, 'Serial', open_port)
    monkeypatch.setattr(imu.rclpy, 'ok', lambda: True)
    imu.IMUDriverNode.driver_loop(node, 'mock-imu')

    assert len(opens) == 3
    assert all(item['port'] == 'mock-imu' for item in opens)
    assert first.closed and second.closed
    assert len(samples) == 2  # No publication until fresh accel AND gyro AND angle.
    np.testing.assert_allclose(samples[-1][0], [300 / 32768 * 16 * 9.8, 0, 0])
    np.testing.assert_allclose(samples[-1][1], [400 / 32768 * 2000 * np.pi / 180, 0, 0])
    np.testing.assert_allclose(samples[-1][2], [200 / 32768 * 180, 0, 0])
    assert imu.key == 0 and not imu.buff and not imu.received_types
    assert len(warnings) == 2


def test_shutdown_interrupts_retry_with_device_absent(monkeypatch):
    stop = Stop(stop_on_retry=True)
    opens = []

    def absent(**kwargs):
        opens.append(kwargs)
        raise imu.serial.SerialException('absent')

    logger = SimpleNamespace(info=lambda _: None, warning=lambda _: None)
    node = SimpleNamespace(baud=115200, stop_event=stop, get_logger=lambda: logger)
    monkeypatch.setattr(imu.serial, 'Serial', absent)
    monkeypatch.setattr(imu.rclpy, 'ok', lambda: True)
    imu.IMUDriverNode.driver_loop(node, 'mock-imu')
    assert len(opens) == 1
    assert stop.waits == [.5]
