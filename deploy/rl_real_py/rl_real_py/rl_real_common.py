"""走路 / 下蹲 / 起身共用的实机节点：模型推理、ROS 通信与日志。

切换由 multi_task.py 管理；上电只保持当前姿态，不自动回站立。
obs_raw: [0:3]=角速度, [3:7]=WXYZ, [7:19]=关节位置, [19:31]=关节速度（实机序）。
"""
import os
import sys
import time
import csv
import datetime
import json
import queue
import threading
import termios
import tty
import fcntl
from pathlib import Path

import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Float64MultiArray, String
from sensor_msgs.msg import JointState, Imu, Joy
from ament_index_python.packages import get_package_share_directory

from .deployment_config import load_settings
from .motion_reference import MotionReference


from .policy_runtime import Policy, TermGroupedHistory, gravity_from_quat
from .hardware_adapter import imu_to_body, joint_order
from .joint_feedback import JointFeedbackFrame


class RL_real(Node, Policy):
    motion = None
    multi = None
    joint_target_limits = 'training_export'
    w1196_contract_version = 3

    def __init__(self):
        super().__init__("rl_real")
        self.preflight_only = self.declare_parameter("preflight_only", False).value

        # ---------- 读部署配置 (硬件相关) ----------
        pkg = get_package_share_directory("rl_real_py")
        source_config = Path(__file__).resolve().parents[1] / "configs/common.yaml"
        default_config = source_config if source_config.is_file() else Path(pkg) / "configs/common.yaml"
        config_file = self.declare_parameter("config_file", str(default_config)).value
        cfg, run_dir, repo = load_settings(config_file)
        self.record_policy_csv = cfg.get('record_policy_csv', True)
        if not isinstance(self.record_policy_csv, bool):
            raise ValueError('record_policy_csv must be true or false')
        self.imu_mount = cfg.get('hardware', {}).get('imu_to_body_wxyz', [0., 1., 0., 0.])
        imu_to_body([1., 0., 0., 0.], [0., 0., 0.], self.imu_mount)
        self.topics = cfg.get('topics', {})

        Policy.__init__(self, cfg, run_dir, repo)

        # ---------- 速度来源 / 交互 ----------
        # 手柄消息超时后归零；键盘指令由空格清零。
        self.ctrl_timeout = float(cfg.get("ctrl_timeout", 0.4))
        self.deadzone = float(cfg.get("deadzone", 0.12))
        kb = cfg.get("keyboard", {})
        self.kb_step = float(kb.get("step", 0.1))

        # ---------- 运行状态 ----------
        self.target_real = self.default_real.copy()
        self.target_pub = self.default_real.copy()
        self.tick = 0

        self._motor_vel = np.zeros(12, np.float32)   # 驱动转换后的关节速度 msg.velocity (实机序, 始终记录)
        self._motor_tau = np.zeros(12, np.float32)   # 驱动 effort msg.effort（电流相关、未标定输出力矩） (实机序, 始终记录)
        self._received_joint = self._received_imu = False
        self._last_joint_rx = self._last_imu_rx = self._last_health_rx = -1e9
        self._motor_health = None
        self._joint_feedback = None
        self._prev_buttons = []
        # 指令源由统一状态机合成。
        self._joy_cmd = np.zeros(3, np.float32)
        self._last_joy_rx = -1e9
        self._kb_cmd = np.zeros(3, np.float32)          # 键盘累加指令(空格清零)
        self._log_queue = self._log_path = None
        self._log_threads = []

        self.atomic_joint_feedback = cfg.get('controller') == 'walk_only'
        if self.atomic_joint_feedback:
            try:
                from armcontrol.msg import JointFeedback
                from rclpy.type_support import check_for_type_support
                check_for_type_support(JointFeedback)
            except (ImportError, AttributeError) as error:
                raise RuntimeError('Rebuild and source control_ws: missing JointFeedback type support') from error
            from .walk_only import WalkOnlyController
            self.multi = WalkOnlyController(self, cfg, repo)
        else:
            from .multi_task import MultiTaskController
            self.multi = MultiTaskController(self, cfg, repo)
        print(f"[config] {config_file}\n[run] {run_dir}")
        if self.preflight_only:
            print("[preflight] PASS：配置/模型/观测/参考检查完成；未创建控制话题、未使能电机。")
            return

        # ---------- 通信 ----------
        joint_topic = self.topics.get('joint_state', '/left_joint_states')
        if self.atomic_joint_feedback:
            self.create_subscription(JointFeedback, joint_topic + '/feedback', self._on_joint_feedback, 1)
        else:
            self.create_subscription(JointState, joint_topic, self._on_joint, 5)
            self.create_subscription(Float64MultiArray, self.topics.get('motor_health', '/sysid_motor_health'), self._on_motor_health, 5)
        self.create_subscription(Imu, self.topics.get('imu', '/imu'), self._on_imu, 5)
        # 标准化输入与原始 /joy 隔离，避免 joy_node 的设备相关编号混入控制。
        self.create_subscription(Joy, self.topics.get('gamepad', '/gamepad'), self._on_joy, 5)
        # 电机状态仅记录告警，不自动中断策略。
        self.create_subscription(String, self.topics.get('motor_warn', '/motor_warn'), self._on_motor_warn, 20)
        self.pub = self.create_publisher(Float64MultiArray, self.topics.get('command', '/dog_joint_pos'), QoSProfile(depth=1))
        self.create_timer(self.pub_dt, self._tick)

        self.get_logger().info(
            f"walk={run_dir.name}  obs={self.num_obs}x{self.num_history}  "
            f"pub={1/self.pub_dt:.0f}Hz  policy={1/(self.pub_dt*self.decimation):.0f}Hz  "
            f"period={self.gait_period}s")

    def _current_state_ready(self):
        """首次接管需要一组可用反馈，以原样保持当前角度。"""
        reason = None
        quat_norm = np.linalg.norm(self.obs_raw[3:7].astype(np.float64))
        if not self._received_joint or not self._received_imu:
            reason = "尚未收到完整关节或 IMU 反馈"
        elif not np.all(np.isfinite(self.obs_raw)):
            reason = "关节/速度/IMU 含 NaN 或 Inf"
        elif not np.isfinite(quat_norm) or abs(quat_norm - 1.0) > 0.1:
            reason = f"IMU 四元数无效（范数 {quat_norm:.5f}，应接近 1）"
        if reason is not None:
            self.get_logger().warn(f"当前姿态不可接管: {reason}", throttle_duration_sec=1.0)
            return False
        return True

    def _capture_current_target(self):
        if not self._current_state_ready():
            return False
        self.target_real = self.obs_raw[7:19].copy()
        self.target_pub = self.target_real.copy()
        return True

    # ------------------------------------------------------------------ 主循环
    def _tick(self):
        self.tick += 1
        self._read_keys()
        self.multi.tick()

    def _publish_target(self):
        if self.target_pub.shape != (12,) or not np.isfinite(self.target_pub).all():
            self.get_logger().warn("下发目标维度错误或含 NaN/Inf，拒绝发布")
            return
        m = Float64MultiArray()
        m.data = self.target_pub.tolist()
        self.pub.publish(m)

    def _clear_cmd_sources(self):
        """清空速度残留；手柄接收时间仅由实际收到的有效消息更新。"""
        self.cmd[:] = 0.0
        self._kb_cmd[:] = 0.0
        self._joy_cmd[:] = 0.0

    # ------------------------------------------------------------------ 回调
    def _on_motor_warn(self, msg):
        """只报告电机状态，不改变控制状态。"""
        # The driver's legacy topic carries both normal state changes and faults.
        # Health feedback, not the log severity, governs the walking interlocks.
        level = 'error'
        try:
            entries = json.loads(msg.data)['errors']
            states = [entry['err'] for entry in entries] if isinstance(entries, list) else []
            if states and all(state == '使能' for state in states):
                level = 'info'
            elif states and all(state in ('使能', '失能') for state in states):
                level = 'warn'
        except (ValueError, TypeError, KeyError):
            pass  # Keep malformed or unknown reports visible as errors.
        # Humble caches severity by source call site. A single dynamic logging
        # call crashes when a normal enable message is followed by a fault.
        message = f"/motor_warn: {msg.data}"
        if level == 'info':
            self.get_logger().info(message)
        elif level == 'warn':
            self.get_logger().warn(message)
        else:
            self.get_logger().error(message)

    def _on_motor_health(self, msg):
        values = np.asarray(msg.data, dtype=np.float64)
        if values.shape != (48,) or not np.isfinite(values).all():
            self._motor_health = None
            return
        self._motor_health = values.reshape(12, 4)
        self._last_health_rx = time.monotonic()

    def _on_joint_feedback(self, msg):
        try:
            frame = JointFeedbackFrame.from_message(msg, self.real_joint_names,
                                                    self.get_clock().now().nanoseconds, time.monotonic())
        except (ValueError, IndexError) as error:
            self._received_joint = False
            self._joint_feedback = None
            self.get_logger().warn(f'Invalid armcontrol JointFeedback: {error}', throttle_duration_sec=1.0)
            return
        # Callbacks and inference use the same mutually exclusive executor group.
        self.obs_raw[7:19] = frame.position
        self.obs_raw[19:31] = frame.velocity
        self._motor_vel, self._motor_tau = frame.velocity, frame.effort
        self._received_joint = True
        self._last_joint_rx = frame.received_at
        self._joint_feedback = frame

    def _on_joint(self, msg):
        try:
            order = joint_order(msg.name, self.real_joint_names)
            position = np.asarray(msg.position, np.float32)[order]
            velocity = np.asarray(msg.velocity, np.float32)[order]
            if not np.isfinite([position, velocity]).all():
                raise ValueError('Nonfinite joint feedback')
        except (ValueError, IndexError):
            self._received_joint = False
            self.get_logger().warn("需要按名称对应的完整 12 关节有限反馈", throttle_duration_sec=1.0)
            return
        self.obs_raw[7:19] = position
        self._motor_vel = velocity
        self.obs_raw[19:31] = self._motor_vel
        # effort 只记录；驱动已经转换为关节方向。
        if len(msg.effort) > max(order):
            self._motor_tau = np.asarray(msg.effort, np.float32)[order]
        self._received_joint = True
        self._last_joint_rx = time.monotonic()

    def _on_imu(self, msg):
        try:
            quaternion, omega = imu_to_body(
                [msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z],
                [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], self.imu_mount)
        except ValueError:
            self._received_imu = False
            return
        self.obs_raw[0:3] = omega
        self.obs_raw[3:7] = quaternion
        self._received_imu = True
        self._last_imu_rx = time.monotonic()

    def _on_joy(self, msg):
        axes = np.asarray(msg.axes, np.float32)
        if axes.shape != (6,) or len(msg.buttons) < 15 or not np.isfinite(axes).all():
            self.get_logger().warn("忽略格式错误的 /gamepad 消息", throttle_duration_sec=1.0)
            return
        axes = self.multi.movement_axes(axes, msg.buttons)
        # 比例式(回中即0)；手柄停发时由状态机归零。
        self._joy_cmd[:] = axes * np.where(axes >= 0.0, self.cmd_max, -self.cmd_min)
        self._last_joy_rx = time.monotonic()
        self.multi.joy(msg)

    def _read_keys(self):
        try:
            # 非阻塞文本流空读会在解码器内抛 TypeError；控制键均为 ASCII。
            chars = os.read(sys.stdin.fileno(), 4096).decode("ascii", errors="ignore")
        except (IOError, OSError):
            chars = ""
        self.multi.keys(chars)

    # ------------------------------------------------------------------ 记录
    @staticmethod
    def _write_log(path, header, rows):
        with open(path, "w", newline="") as log_f:
            writer = csv.writer(log_f)
            writer.writerow(header)
            for i, row in enumerate(iter(rows.get, None), 1):
                writer.writerow(row)
                if i % 50 == 0:
                    log_f.flush()

    def _open_log(self, p):
        if not self.record_policy_csv:
            print('[record] Policy CSV disabled by common.yaml', flush=True)
            return
        directory = p.run_dir / "sim2real"
        os.makedirs(directory, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self._log_path = os.path.join(directory, f"{ts}.csv")
        header = (["t", "cmd_vx", "cmd_vy", "cmd_yaw", "wx", "wy", "wz",
                   "qw", "qx", "qy", "qz", "gx", "gy", "gz"]
            + [f"q{i}" for i in range(12)]                     # 关节位置(实机序)
            + [f"qd{i}" for i in range(12)]                    # obs 使用驱动关节速度(实机序)
            + [f"mvel{i}" for i in range(12)]                  # 驱动转换后的关节速度 msg.velocity(实机序)
            + [f"tau{i}" for i in range(12)]                   # 驱动 effort msg.effort（电流相关、未标定输出力矩）(实机序; 与 q/mvel 同关节帧)
            + [f"obs{i}" for i in range(p.num_obs)]         # 单帧观测(仿真序)
            + [f"act{i}" for i in range(p.num_actions)]     # 策略动作(仿真序)
            + [f"cmd{i}" for i in range(p.num_actions)])    # 下发目标角(实机序)
        header += ["motion_frame", "reference_time", "policy_ms"] + [f"pub{i}" for i in range(12)]
        header += ["task", "state", "requested_vx", "requested_vy", "requested_yaw"]
        if self.multi.stand_blend is not None:
            header += ["stand_policy", "walk_weight"]
        if p.forward_start_phase:
            header += ["policy_step", "forward_start_wait"]
        if self.atomic_joint_feedback:
            header += ['joint_stamp_ns', 'joint_delivery_s', 'joint_oldest_at_inference_s',
                       'left_pending_bytes', 'right_pending_bytes', 'left_backlog', 'right_backlog']
            for field in ('age_s', 'generation', 'fault_events'):
                header += [f'{name}_{field}' for name in self.real_joint_names]
            header += ['feedback_cached_inferences_total', 'feedback_held_publications_total',
                       'feedback_recoveries_total']
        # ponytail: 不设上限，保证控制线程绝不等待磁盘；持续数小时部署时再改成有界丢行队列。
        self._log_queue = queue.SimpleQueue()
        thread = threading.Thread(
            target=self._write_log, args=(self._log_path, header, self._log_queue), daemon=True)
        self._log_threads.append(thread)
        thread.start()
        print(f"\n记录 -> {self._log_path}")

    def _log_row(self, terms, p):
        if self._log_queue is None:
            return
        frame = self.multi.inference_feedback if self.atomic_joint_feedback else None
        obs = self.multi.inference_obs if self.atomic_joint_feedback else self.obs_raw
        g = gravity_from_quat(obs[3:7])
        row = ([time.monotonic() - p.run_t0, *p.effective_cmd,
                *obs[0:3], *obs[3:7], *g,
                *obs[7:19], *obs[19:31],
                *(frame.velocity if frame is not None else self._motor_vel),
                *(frame.effort if frame is not None else self._motor_tau),
                *np.concatenate(terms), *p.last_action, *self.target_real])
        row += [p.motion.frame if p.motion else -1, p.motion.frame / p.motion.fps if p.motion else 0.,
                self.multi.policy_ms, *self.target_pub]
        row = [round(float(v), 6) for v in row]
        row += [self.multi.active, self.multi.state, *map(float,p.cmd)]
        if self.multi.stand_blend is not None:
            blend = self.multi.stand_blend
            row += [blend.stand.run_dir.name, blend.walk_weight]
        if p.forward_start_phase:
            row += [p.policy_step, int(p.forward_start_phase.waiting)]
        if frame is not None:
            row += [frame.stamp_ns, frame.delivery_delay, frame.oldest_age(self.multi.inference_time),
                    *frame.pending_bytes, *map(int, frame.backlog), *frame.age,
                    *frame.generation, *frame.fault_events]
            row += [self.multi.cached_inferences, self.multi.held_publications, self.multi.feedback_recoveries]
        self._log_queue.put(row)

    def _close_log(self):
        if self._log_queue is not None:
            self._log_queue.put(None)
            print(f"\n已保存 -> {self._log_path}")
            self._log_queue = self._log_path = None

    def _join_logs(self):
        for thread in self._log_threads:
            thread.join(timeout=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    fd = None
    try:
        node = RL_real()
        if node.preflight_only:
            return
        if not sys.stdin.isatty():
            raise RuntimeError("实机控制需要交互终端；仅离线预检可使用 preflight_only:=true")
        fd = sys.stdin.fileno()
        old_term = termios.tcgetattr(fd)
        old_flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        tty.setcbreak(fd)
        fcntl.fcntl(fd, fcntl.F_SETFL, old_flags | os.O_NONBLOCK)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node._close_log()
            node._join_logs()
            node.destroy_node()
        if fd is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
            fcntl.fcntl(fd, fcntl.F_SETFL, old_flags)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
