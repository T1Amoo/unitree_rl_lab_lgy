"""W1196 walking controller based on the colleague's task controller.

Keep measured posture on entry; walk requires a fresh neutral-input request.
Stop holds the last target. Returning to nominal pose is a separate manual action.
"""
import time
import numpy as np
from .joint_feedback import DEFAULT_MAX_AGE, DEFAULT_MAX_SKEW
from .multi_task import MultiTaskController
from .policy_runtime import gravity_from_quat


class WalkOnlyController(MultiTaskController):
    KEYS = {"1": "walk", "4": "return_stand", "0": "halt", "r": "reset"}

    def __init__(self, node, cfg, root):
        if cfg['tasks'].get('crouch') or cfg['tasks'].get('rise'):
            raise ValueError('walk_only requires crouch/rise disabled')
        self.guards = {'max_joint_age': DEFAULT_MAX_AGE, 'max_joint_skew': DEFAULT_MAX_SKEW, **cfg['walk_validation']}
        if set(self.guards) != {'feedback_timeout', 'max_start_joint_error', 'max_start_tilt',
                                'max_joint_age', 'max_joint_skew'}:
            raise ValueError('Incomplete walk_validation settings')
        if any(not np.isfinite(v) or v <= 0 for v in self.guards.values()):
            raise ValueError('walk_validation settings must be positive finite values')
        self.fault_reason = None
        self.command_source = None
        self.previous_frame = None
        self.coherent_frame = self.control_frame = None
        self.hold_since = self.resume_blend = None
        self.blend_next_target = False
        self.cached_inferences = self.held_publications = self.feedback_recoveries = 0
        super().__init__(node, cfg, root)

    def feedback_error(self):
        n, now = self.n, time.monotonic()
        if not n._current_state_ready():
            return '关节或 IMU 反馈无效'
        timeout = self.guards['feedback_timeout']
        if now - n._last_imu_rx > timeout:
            return 'IMU 反馈超时'
        frame = n._joint_feedback
        if frame is None:
            return '缺少完整的 12 电机同步反馈'
        return frame.feedback_error(self.previous_frame, now, self.guards, require_enabled=True)

    def show_status(self):
        labels = {'wait_current': '等待完整反馈', 'stand_ready': '保持当前姿态',
                  'standing_transition': '慢回准备姿态', 'walking': f'{self.n.run_dir.name} 行走',
                  'stopped': '停止锁存'}
        print(f'[walk] {labels.get(self.state, self.state)} | 1/LB+A 开始；'
              '0/Start/B 停策略并保持目标；停止后可直接 4/LB+Start 慢回准备姿态；R/Back 仅解锁；'
              '空格只清零速度（不停止策略）', flush=True)

    def request(self, task):
        if task == 'stop':
            task = 'halt'
        if task in ('crouch', 'rise'):
            return self.reject('当前仅启用走路')
        if task in ('walk', 'return_stand', 'reset'):
            reason = self.feedback_error()
            if reason:
                return self.reject(reason)
        if task == 'walk':
            n = self.n
            if np.any(n._kb_cmd) or np.any(n._joy_cmd):
                return self.reject('先清零键盘速度并将手柄回中，再启动')
            error = np.max(np.abs(n.obs_raw[7:19] - self.pose_q['stand']))
            if error > self.guards['max_start_joint_error']:
                return self.reject(f'离准备姿态过远（最大偏差 {error:.3f} rad）；先支撑并手动慢回姿态')
            g = gravity_from_quat(n.obs_raw[3:7])
            if np.arccos(np.clip(-g[2], -1., 1.)) > self.guards['max_start_tilt']:
                return self.reject('机身倾角超出启动范围')
        accepted = super().request(task)
        if accepted and task in ('walk', 'return_stand', 'reset'):
            self.hold_since = self.resume_blend = None
            self.blend_next_target = False
            self.coherent_frame = self.n._joint_feedback
        if accepted and task == 'reset':
            self.fault_reason = None
        return accepted

    def halt(self, reason):
        self.hold_since = self.resume_blend = None
        self.blend_next_target = False
        super().halt(reason)

    def policy_target(self, policy):
        # For a new handover request() has just validated the live snapshot.
        frame = self.n._joint_feedback if self.active is None else self.control_frame
        latest_obs = self.n.obs_raw
        self.inference_feedback = frame
        self.inference_time = time.monotonic()
        self.inference_obs = latest_obs.copy()
        self.inference_obs[7:19] = frame.position
        self.inference_obs[19:31] = frame.velocity
        if frame is not self.n._joint_feedback:
            self.cached_inferences += 1
        try:
            # obs_raw may alias the walking Policy itself. Only substitute for
            # this inference; incoming joint/IMU callbacks retain their buffer.
            self.n.obs_raw = self.inference_obs
            return super().policy_target(policy)
        except Exception as error:
            if self.active is not None:
                self.halt(f'策略推理异常: {error}')
            raise
        finally:
            self.n.obs_raw = latest_obs

    def set_policy_target(self, target, now):
        held = self.n.target_pub
        super().set_policy_target(target, now)
        if self.blend_next_target:
            self.resume_blend = (now, held, self.n.target_pub)
            self.blend_next_target = False
            self.n.target_pub = held
        else:
            self.resume_blend = None

    def tick(self):
        n, now = self.n, time.monotonic()
        frame = n._joint_feedback
        timeout = self.guards['feedback_timeout']
        hard_error = None
        if now - n._last_imu_rx >= timeout or not getattr(n, '_received_imu', True):
            hard_error = 'IMU 反馈无效或超时'
        elif frame is not None:
            hard_error = frame.hardware_error(self.previous_frame, require_enabled=True)
            if not hard_error and not n._current_state_ready():
                hard_error = '关节或 IMU 反馈无效'
        if frame is not None:
            self.previous_frame = frame
        if self.state == 'walking' and self.command_source == 'gamepad' and now - n._last_joy_rx > n.ctrl_timeout:
            hard_error = hard_error or '手柄通信超时'
        timing_error = frame.timing_error(now, self.guards) if frame is not None else '缺少关节快照'
        last = self.coherent_frame
        if self.hold_since is not None and last is not None and last.oldest_age(now) >= timeout:
            # A returning snapshot can arrive between the last hold tick and
            # this one. Preserve the configured maximum outage duration.
            hard_error = hard_error or '连续缺少可用关节反馈超过反馈超时'
        if not hard_error and not timing_error:
            last = self.coherent_frame = frame
        if timing_error and (last is None or last.oldest_age(now) >= timeout):
            hard_error = hard_error or f'超时未取得可用的完整关节反馈：{timing_error}'
        if hard_error:
            self.coherent_frame = self.control_frame = None
            if self.has_target and self.state != 'stopped':
                self.fault_reason = hard_error
                self.halt(hard_error)
            return

        self.control_frame = last
        if timing_error and (self.state != 'walking' or last.oldest_age(now) > self.guards['max_joint_age']):
            if self.has_target:
                if self.hold_since is None:
                    self.hold_since = now
                    self.resume_blend = None
                self.held_publications += 1
                n._publish_target()
            return

        if self.hold_since is not None:
            duration = now - self.hold_since
            if self.state == 'standing_transition':
                self.state_since += duration
            if self.state == 'walking':
                self.activated_at += duration
                self.blend_next_target = True
            self.hold_since = None
            self.feedback_recoveries += 1
        if self.pending_target is not None and self.inference_feedback.oldest_age(now) > self.guards['max_joint_age']:
            # Initial actor output has never been applied. Rebuild its history
            # with current feedback on the next inference tick.
            self.pending_target = None
            self.policies['walk'].reset()
        if self.resume_blend is not None:
            start, held, goal = self.resume_blend
            weight = min((now-start) / max(n.step_dt-n.pub_dt, n.pub_dt), 1.)
            n.target_pub = ((1-weight)*held + weight*goal).astype(np.float32)
            if weight == 1.:
                self.resume_blend = None
        super().tick()

    def joy(self, msg):
        was_walking = self.state == 'walking'
        super().joy(msg)
        if not was_walking and self.state == 'walking':
            self.command_source = 'gamepad'

    def keys(self, chars):
        was_walking = self.state == 'walking'
        super().keys(chars)
        if not was_walking and self.state == 'walking':
            self.command_source = 'keyboard'
