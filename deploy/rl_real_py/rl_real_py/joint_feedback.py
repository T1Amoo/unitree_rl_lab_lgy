"""Timing and status of the exact armcontrol snapshot consumed by a policy."""
from dataclasses import dataclass

import numpy as np

from .hardware_adapter import joint_order


DEFAULT_MAX_AGE = 0.040
DEFAULT_MAX_SKEW = 0.020


@dataclass(frozen=True)
class JointFeedbackFrame:
    stamp_ns: int
    received_at: float
    delivery_delay: float
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    age: np.ndarray
    generation: np.ndarray
    status: np.ndarray
    fault_events: np.ndarray
    pending_bytes: tuple
    backlog: tuple
    io_errors: tuple

    @classmethod
    def from_message(cls, msg, real_names, now_ros_ns, now_mono):
        joints = msg.joints
        order = joint_order(joints.name, real_names)
        if len(joints.name) != 12:
            raise ValueError('expected exactly 12 named joints')

        def ordered(values, dtype):
            a = np.asarray(values, dtype=dtype)
            if a.shape != (12,):
                raise ValueError('incomplete motor feedback field')
            return a[order]

        stamp = joints.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if not 0 < stamp_ns <= now_ros_ns:
            raise ValueError('driver timestamp missing or in future')
        q = ordered(joints.position, np.float32)
        dq = ordered(joints.velocity, np.float32)
        effort = ordered(joints.effort, np.float32)
        age = ordered(msg.age_seconds, np.float64)
        if not np.isfinite([q, dq, effort, age]).all() or np.any(age < 0):
            raise ValueError('invalid values in joint feedback')
        return cls(stamp_ns, now_mono, (now_ros_ns - stamp_ns) * 1e-9,
                   q, dq, effort, age, ordered(msg.generation, np.uint64),
                   ordered(msg.status, np.uint8), ordered(msg.fault_events, np.uint64),
                   tuple(msg.pending_bytes), tuple(msg.backlog), tuple(msg.io_errors))

    def oldest_age(self, now):
        return self.age.max() + self.delivery_delay + now - self.received_at

    def hardware_error(self, prev, *, require_enabled):
        if np.any(self.status > 1) or (require_enabled and np.any((self.generation > 0) & (self.status == 0))):
            return '部分电机未使能或存在故障'
        if prev is not None:
            if not np.array_equal(self.fault_events, prev.fault_events):
                return '从上次控制检查到本帧有新增电机故障'
            if self.stamp_ns < prev.stamp_ns or np.any(self.generation < prev.generation):
                return '电机反馈时间或更新计数回退'
        return None

    def timing_error(self, now, guards):
        if np.any(self.generation == 0):
            return '缺少完整的 12 电机同步反馈'
        if any(self.backlog) or min(self.pending_bytes) < 0:
            return f'串口尚未读到最新反馈，左右待收字节 {self.pending_bytes}'
        spread = np.ptp(self.age)
        if spread > guards.get('max_joint_skew', DEFAULT_MAX_SKEW):
            return f'12 个关节的反馈更新时间相差 {spread * 1000:.1f} ms'
        oldest = self.oldest_age(now)
        if oldest > guards.get('max_joint_age', DEFAULT_MAX_AGE):
            return f'最旧关节反馈已过期 {oldest * 1000:.1f} ms（含消息传递与等待）'
        return None

    def feedback_error(self, prev, now, guards, *, require_enabled):
        if prev is not None and self.io_errors != prev.io_errors:
            return '从上次控制检查到本帧有新增端口错误'
        return self.hardware_error(prev, require_enabled=require_enabled) or self.timing_error(now, guards)
