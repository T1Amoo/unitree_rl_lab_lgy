"""Shared W1196 policy inference, observations and action mapping; no ROS imports."""
import hashlib
import os
import time
from pathlib import Path
import numpy as np
import yaml
from .motion_reference import MotionReference
from .deployment_config import validate_actuators

def gravity_from_quat(q):
    """投影重力(机体系), q = [w, x, y, z]。"""
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y),
                     -2 * (z * y + w * x),
                     1 - 2 * (w * w + z * z)], dtype=np.float32)


class TermGroupedHistory:
    """IsaacLab term-grouped 历史: 每 term 各拼 N 帧, 再把所有 term 拼接。"""

    def __init__(self, term_dims, hist_len):
        lengths = [hist_len] * len(term_dims) if isinstance(hist_len, int) else hist_len
        if len(lengths) != len(term_dims) or any(int(n) != n or n < 1 for n in lengths):
            raise ValueError('Invalid per-term history lengths')
        self.buffers = [np.zeros((n, d), np.float32) for d, n in zip(term_dims, lengths)]
        self.ready = False

    def update(self, terms):
        if len(terms) != len(self.buffers):
            raise ValueError('Observation term count mismatch')
        for buf, obs in zip(self.buffers, terms):
            if np.asarray(obs).shape != buf.shape[1:] or not np.isfinite(obs).all():
                raise ValueError('Invalid observation term')
            if not self.ready:
                buf[:] = obs           # 首帧: 用当前观测填满历史
            else:
                buf[:-1] = buf[1:]
                buf[-1] = obs
        self.ready = True
        return np.concatenate([b.flatten() for b in self.buffers])


class ForwardStartPhase:
    """Delay a fresh straight-forward request from quiet stance until one policy tick."""

    def __init__(self, period, dt, phase_s):
        self.period_ticks = round(period / dt)
        self.anchor_tick = round(phase_s / dt)
        if (not np.isclose(self.period_ticks * dt, period) or not 0 <= phase_s < period
                or not np.isclose(self.anchor_tick * dt, phase_s) or self.anchor_tick >= self.period_ticks):
            raise ValueError("Forward start phase must lie on a policy tick within the fixed gait period")
        self.reset()

    def reset(self):
        self.quiet_since = None
        self.waiting = False

    def should_wait(self, tick, cmd, obs):
        # A return to neutral cancels pending motion. Never queue a command for later.
        still = (np.linalg.norm(obs[:3]) <= .35 and np.max(np.abs(obs[19:31])) <= .50
                 and -gravity_from_quat(obs[3:7])[2] >= np.cos(np.deg2rad(10.)))
        if not still:
            self.reset()
            return False
        if not np.any(cmd):
            self.waiting = False
            if self.quiet_since is None:
                self.quiet_since = tick
            return False
        straight = cmd[0] > 0 and cmd[1] == 0 and cmd[2] == 0
        rested = self.quiet_since is not None and tick - self.quiet_since >= self.period_ticks
        if straight and rested and tick % self.period_ticks != self.anchor_tick:
            self.waiting = True
            return True
        self.reset()
        return False


class StandWalkBlend:
    """Run both actors on one feedback frame and blend in their common action space."""

    def __init__(self, walk, stand, command_ramp_s=.5, stop_bridge=None):
        self.walk, self.stand = walk, stand
        for name in ('action_scale', 'action_offset', 'default_sim', 'real2sim', 'sim2real',
                     'action_clip', 'target_clip', 'step_dt'):
            if not np.array_equal(getattr(walk, name), getattr(stand, name)):
                raise ValueError(f'walk / stand incompatible {name}')
        zero_only = stand.gait_gate_by_cmd and not (np.any(stand.cmd_min) or np.any(stand.cmd_max))
        zero_in_range = np.all(stand.cmd_min <= 0.) and np.all(stand.cmd_max >= 0.)
        if (walk.motion is not None or stand.motion is not None or
                not (zero_only or (stand.gait_constant_zero and zero_in_range))):
            raise ValueError('stand needs a zero-only gated actor or a clockless actor trained at zero command')
        self.blend_ticks = round(.2 / walk.step_dt)
        if self.blend_ticks < 1 or not np.isclose(self.blend_ticks * walk.step_dt, .2):
            raise ValueError('0.20 s handoff must span an integer number of policy ticks')
        if (isinstance(command_ramp_s, bool) or not isinstance(command_ramp_s, (int, float))
                or not np.isfinite(command_ramp_s) or command_ramp_s <= 0):
            raise ValueError('stand_walk_command_ramp_s must be a positive finite duration')
        # Rates apply to the walking observation, before inference. Keep a stricter
        # trained rate if one exists. A disabled command axis stays exactly zero.
        self.command_ramp_s = command_ramp_s
        rates = np.maximum(-walk.cmd_min, walk.cmd_max) / command_ramp_s
        walk.command_slew = rates if walk.command_slew is None else np.minimum(rates, walk.command_slew)
        self.walk_history = None
        self.ticks = 0
        self.walk_weight = 0.

        self.stop_action_limit = None
        self.stop_age = None
        self.was_moving = False
        if stop_bridge is not None:
            self._configure_stop_bridge(stop_bridge)

    def _configure_stop_bridge(self, cfg):
        walk, stand = self.walk, self.stand
        if (cfg['walk_policy'], cfg['stand_policy']) != (walk.run_dir.name, stand.run_dir.name):
            return
        for role, policy in (('walk', walk), ('stand', stand)):
            model = policy.run_dir / 'exported/policy.onnx'
            if hashlib.sha256(model.read_bytes()).hexdigest() != cfg[role + '_onnx_sha256']:
                raise ValueError(f'Stand/walk stop bridge does not match the {role} ONNX')
        limit, hold, release = (cfg[key] for key in ('residual_limit_deg', 'hold_s', 'release_s'))
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or x <= 0
               for x in (limit, hold, release)):
            raise ValueError('The stop bridge requires positive finite angle and durations')
        if not np.array_equal(stand.action_offset, stand.default_sim) or np.any(stand.action_scale <= 0):
            raise ValueError('The stop bridge requires default-centered actions with positive scale')
        self.stop_action_limit = np.deg2rad(limit) / stand.action_scale
        self.stop_hold_s, self.stop_release_s = hold, release

    def _stand_stop_action(self, action, starting_stop):
        # During walking the stand history contains gait observations. Give its
        # residual time to settle around the default while both actors keep observing.
        if starting_stop:
            self.stop_age = 0.
        elif self.stop_age is not None:
            self.stop_age += self.walk.step_dt
        if self.stop_age is None or self.stop_age >= self.stop_hold_s + self.stop_release_s:
            self.stop_age = None
            return action
        t = np.clip((self.stop_age - self.stop_hold_s) / self.stop_release_s, 0., 1.)
        raw_weight = t*t*(3. - 2.*t)
        bounded = np.clip(action, -self.stop_action_limit, self.stop_action_limit)
        return (1. - raw_weight)*bounded + raw_weight*action

    def action(self, walk_obs):
        walk, stand = self.walk, self.stand
        # A fresh handover and an expired pending first target each reset walk.hist.
        if self.walk_history is not walk.hist:
            self.walk_history = walk.hist
            stand.reset()
            self.stop_age = None
            self.was_moving = False
            self.ticks = 0
        stand.policy_step = walk.policy_step
        stand.obs_raw[:] = walk.obs_raw
        stand.cmd.fill(0.)
        stand.last_action[:] = walk.last_action
        moving = bool(np.any(walk.effective_cmd))
        # A sign reversal can pass through exactly zero for a tick. The operator
        # is still asking to walk, so continue the handoff without a stand pulse.
        if self.ticks and np.any(walk.cmd) and not (walk.forward_start_phase and walk.forward_start_phase.waiting):
            moving = True
        starting_stop = self.was_moving and not moving and self.ticks > 0
        self.was_moving = moving
        self.ticks = min(self.ticks + 1, self.blend_ticks) if moving else max(self.ticks - 1, 0)
        t = self.ticks / self.blend_ticks
        self.walk_weight = t*t*(3.-2.*t)
        actions = np.asarray([walk._infer(walk_obs), stand._infer(stand.observation())], dtype=np.float32)
        if actions.shape != (2, walk.num_actions) or not np.isfinite(actions).all():
            raise ValueError('walk / stand actors require finite 12D outputs')
        if walk.action_clip is not None:
            np.clip(actions, -walk.action_clip, walk.action_clip, out=actions)
        if self.stop_action_limit is not None:
            actions[1] = self._stand_stop_action(actions[1], starting_stop)
        return self.walk_weight * actions[0] + (1.-self.walk_weight) * actions[1]


class ForwardHeadingHold:
    """Hold body heading during straight travel. Reverse travel is opt-in."""

    def __init__(self, gain, max_rate, deadband_deg, min_forward, *, include_reverse=False):
        values = np.asarray([gain, max_rate, deadband_deg, min_forward], dtype=float)
        if not np.isfinite(values).all() or min(gain, max_rate, min_forward) <= 0 or not 0 <= deadband_deg < 180:
            raise ValueError('Invalid forward heading hold settings')
        self.gain = gain
        self.max_rate = max_rate
        self.deadband = np.deg2rad(deadband_deg)
        self.min_forward = min_forward
        self.include_reverse = include_reverse
        self.reference = None
        self.reverse = False

    def apply(self, command, quaternion):
        vx, vy, turn = command
        reverse = vx < 0
        if abs(vx) < self.min_forward or (reverse and not self.include_reverse) or vy != 0 or turn != 0:
            self.reference = None
            return command
        w, x, y, z = quaternion
        yaw = np.arctan2(2 * (w*z + x*y), w*w + x*x - y*y - z*z)
        if self.reference is None or reverse != self.reverse:
            self.reference = yaw
            self.reverse = reverse
        delta = self.reference - yaw
        error = np.arctan2(np.sin(delta), np.cos(delta))
        correction = self.gain * np.sign(error) * max(0., abs(error) - self.deadband)
        result = command.copy()
        result[2] = np.clip(correction, -self.max_rate, self.max_rate)
        return result


class Policy:
    """一份模型及其独立观测历史；无 ROS 输出。"""
    motion = None
    forward_start_phase = None
    forward_heading_hold = None

    def __init__(self, cfg, run_dir, repo):
        # ---------- 读训练导出的 deploy.yaml (所有模型参数) ----------
        with open(os.path.join(run_dir, "params", "deploy.yaml")) as f:
            dep = yaml.safe_load(f)
        pace_path = Path(run_dir) / 'pace_parameters.json' if dep.get('pace_parameters_sha256') else None
        validate_actuators(dep, pace_parameters=pace_path)
        with open(os.path.join(run_dir, "params", "agent.yaml")) as f:
            agent = yaml.safe_load(f)
        if dep.get("task_type") == "reference_motion_tracking":
            self.motion = MotionReference(dep, repo)
        elif dep.get("real_deployment_supported") is False:
            raise ValueError("此任务未实现实机部署")

        self.default_sim = np.array(dep["default_joint_pos"], np.float32)   # 策略序
        self.num_actions = len(self.default_sim)
        self.action_scale = np.asarray(dep["actions"]["JointPositionAction"]["scale"], np.float32)
        self.action_offset = np.asarray(dep["actions"]["JointPositionAction"].get("offset", self.default_sim), np.float32)
        self.target_clip = dep['actions']['JointPositionAction'].get('clip')
        if self.target_clip is not None:
            self.target_clip = np.asarray(self.target_clip, dtype=np.float32)
            if self.target_clip.shape != (12, 2) or not np.isfinite(self.target_clip).all() or np.any(self.target_clip[:, 0] > self.target_clip[:, 1]):
                raise ValueError('Invalid trained action target clip')
        for values in (self.default_sim, self.action_scale, self.action_offset):
            if values.shape != (12,) or not np.isfinite(values).all():
                raise ValueError("模型动作参数必须为 12 个有限数")
        self.action_clip = dep.get("policy_action_clip", agent.get("clip_actions"))
        if self.action_clip is not None and (not np.isfinite(self.action_clip) or self.action_clip <= 0):
            raise ValueError('policy_action_clip must be finite and positive')
        self.gait_period = float(dep["gait_period"]) if "gait_phase" in dep["observations"] else 1.0
        if not np.isfinite(self.gait_period) or self.gait_period <= 0:
            raise ValueError('gait_period must be finite and positive')
        step_dt = float(dep["step_dt"])
        self.step_dt = step_dt
        command_names = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
        command_ranges = ({name: [0., 0.] for name in command_names} if self.motion is not None
                          else dep["commands"]["base_velocity"]["ranges"])
        self.cmd_min = np.array([command_ranges[name][0] for name in command_names], np.float32)
        self.cmd_max = np.array([command_ranges[name][1] for name in command_names], np.float32)
        if self.motion is None and "velocity_command_limits" in cfg:
            limits = cfg["velocity_command_limits"]
            configured = np.asarray([limits[name] for name in command_names], np.float32)
            if (configured.shape != (3, 2) or not np.isfinite(configured).all()
                    or np.any(configured[:, 0] > 0) or np.any(configured[:, 1] < 0)
                    or np.any(configured[:, 0] < self.cmd_min) or np.any(configured[:, 1] > self.cmd_max)):
                raise ValueError("速度指令截断范围须为有限的 [最小, 最大]，包含零且不能超出训练范围")
            self.cmd_min, self.cmd_max = configured[:, 0], configured[:, 1]

        # 观测项: 顺序 / scale / history 全来自 deploy.yaml
        obs = dep["observations"]
        self.obs_names = list(obs.keys())                                   # 训练时的 obs 顺序
        self.term_scales = [np.array(obs[n]["scale"], np.float32) for n in self.obs_names]
        self.term_dims = [len(s) for s in self.term_scales]
        self.num_obs = sum(self.term_dims)
        self.num_history = int(obs[self.obs_names[0]]["history_length"])
        self.history_lengths = [int(obs[name]['history_length']) for name in self.obs_names]
        self.input_dim = sum(d * n for d, n in zip(self.term_dims, self.history_lengths))
        self.term_clips = [obs[n].get("clip") for n in self.obs_names]
        self.num_commands = 0 if self.motion is not None else len(obs["velocity_commands"]["scale"])
        # legs_static 等"零速静止"策略: gait 相位在零速命令时归零。
        # 直接从 deploy.yaml 的 gait_phase obs 参数自动读 -> 门控策略自动门控, 非门控策略不动。
        gait_params = obs.get("gait_phase", {}).get("params", {})
        self.gait_constant_zero = gait_params.get("constant_zero", False)
        if not isinstance(self.gait_constant_zero, bool):
            raise ValueError('gait_phase.constant_zero must be boolean')
        self.gait_gate_by_cmd = bool(gait_params.get("gate_by_cmd", False))
        self.gait_command_threshold = float(gait_params.get("command_threshold", 0.1))
        self.gait_stop_transition_time = float(gait_params.get("stop_transition_time", 0.0))
        if not np.isfinite(self.gait_stop_transition_time) or self.gait_stop_transition_time < 0.0:
            raise ValueError("gait_phase.stop_transition_time 必须为有限非负数")

        # ---------- 时序 ----------
        self.pub_dt = 1.0 / float(cfg.get("publish_rate", 200))
        self.decimation = max(1, round(step_dt / self.pub_dt))              # 每几次发布跑一次策略
        if not np.isfinite(step_dt) or step_dt <= 0 or not np.isclose(self.decimation * self.pub_dt, step_dt):
            raise ValueError("策略周期必须是发布周期的正整数倍")

        # ---------- 关节序映射 (按名, 硬件事实) ----------
        real = cfg["joint_index_in_real"]
        if len(real) != 12 or set(real) != {n.removeprefix('joint_') for n in dep['joint_names']}:
            raise ValueError('Real joint order must name each model joint exactly once')
        self.real_joint_names = real
        sim = ([n.removeprefix("joint_") for n in self.motion.joint_names] if self.motion is not None
               else [dep["joint_names"][i].removeprefix("joint_") for i in dep["joint_ids_map"]])
        self.real2sim = [real.index(n) for n in sim]                        # x_sim = x_real[real2sim]
        self.sim2real = [sim.index(n) for n in real]                        # x_real = x_sim[sim2real]
        self.default_real = self.default_sim[self.sim2real].astype(np.float32)
        self.deploy, self.run_dir = dep, Path(run_dir)
        self.obs_raw = np.zeros(31, np.float32)
        self.cmd = np.zeros(3, np.float32)
        self.effective_cmd = np.zeros(3, np.float32)
        running_contract = dep.get('v13_contract', dep.get('v12_contract'))
        rates=dep.get('command_slew_limits')
        if dep.get('deployment_requires_command_slew_alignment') and rates is None:
            raise ValueError('Missing trained command slew limits')
        self.command_slew = None if rates is None else np.asarray(rates,dtype=np.float32)
        if self.command_slew is not None:
            if self.command_slew.shape!=(3,) or not np.isfinite(self.command_slew).all() or np.any(self.command_slew<=0):
                raise ValueError('Command slew limits must be three positive finite values')
            # Scratch V9/V10 store fixed-speed contracts separately from V8's curriculum.
            contract = running_contract if running_contract is not None else dep.get('v10_contract', dep.get('v9_contract', dep.get('speed_curriculum', {})))
            trained_rates = contract.get('command_slew_limits')
            if trained_rates is None or not np.array_equal(self.command_slew,np.asarray(trained_rates,dtype=np.float32)):
                raise ValueError('Command slew limits differ from the training contract')
        self.gait_clock = dep.get('gait_clock')
        hold = cfg.get('forward_heading_hold', {})
        if hold.get('enabled') and hold['policy'] == self.run_dir.name:
            onnx = self.run_dir / 'exported/policy.onnx'
            if hashlib.sha256(onnx.read_bytes()).hexdigest() != hold['onnx_sha256']:
                raise ValueError('Forward heading hold does not match the selected ONNX')
            limit = hold['max_rate_rad_s']
            if limit > min(-self.cmd_min[2], self.cmd_max[2]):
                raise ValueError('Heading correction exceeds configured yaw range')
            include_reverse = hold.get('include_reverse', False)
            if not isinstance(include_reverse, bool):
                raise ValueError('include_reverse must be a boolean')
            self.forward_heading_hold = ForwardHeadingHold(
                hold['gain'], limit, hold['deadband_deg'], hold['min_forward_m_s'], include_reverse=include_reverse)
            print(f"[heading-hold] {self.run_dir.name}: gain={hold['gain']}, max={limit} rad/s, "
                  f"include_reverse={include_reverse}", flush=True)
        start_cfg = cfg.get('forward_start_phase')
        if start_cfg and start_cfg['policy'] == self.run_dir.name:
            onnx = self.run_dir / 'exported/policy.onnx'
            if hashlib.sha256(onnx.read_bytes()).hexdigest() != start_cfg['onnx_sha256']:
                raise ValueError('Forward start phase does not match the selected ONNX')
            if not self.gait_gate_by_cmd or self.gait_clock or self.command_slew is not None or self.motion:
                raise ValueError('Forward start phase requires a fixed gait clock, idle phase gating and direct commands')
            self.forward_start_phase = ForwardStartPhase(self.gait_period, step_dt, start_cfg['phase_s'])
            print(f"[phase-start] {self.run_dir.name}: pure forward after quiet stance at "
                  f"{start_cfg['phase_s']:.2f}/{self.gait_period:.2f} s", flush=True)
        if running_contract is not None and (self.gait_clock is None or self.gait_clock != running_contract['gait_clock']):
            raise ValueError('Running policy export requires the trained forward gait clock')
        self._phase_anchor = 0.
        self._phase_step = None
        self._phase_period = self.gait_period
        self._phase_history = None
        self._command_last_step = None
        self.last_action = np.zeros(self.num_actions, np.float32)
        self.hist = TermGroupedHistory(self.term_dims, self.history_lengths)
        self.run_t0 = None
        self.policy_step = 0
        self._gait_last_motion_time = -np.inf
        self._gait_last_step = -1
        self._gait_history = self.hist
        self.backend = cfg.get('inference_backend', 'onnx')
        self._load_policy(os.path.join(run_dir, "exported"))

    # ------------------------------------------------------------------ 策略
    def _load_policy(self, exported):
        onnx_p = os.path.join(exported, "policy.onnx")
        pt_p = os.path.join(exported, "policy.pt")
        if self.backend == 'onnx' and os.path.exists(onnx_p):
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(onnx_p, sess_options=options, providers=["CPUExecutionProvider"])
            self._in = self._sess.get_inputs()[0].name
            self._out = self._sess.get_outputs()[0].name
            self._infer = self._infer_onnx
            print(f"policy(onnx): {onnx_p}")
        elif self.backend == 'torch' and os.path.exists(pt_p):
            import torch
            self._torch = torch
            torch.set_num_threads(1)
            self._net = torch.jit.load(pt_p, map_location="cpu")
            self._net.eval()
            self._infer = self._infer_pt
            print(f"policy(pt): {pt_p}")
        else:
            raise FileNotFoundError(f"{exported}: missing policy for explicitly selected backend {self.backend}")

    def _infer_onnx(self, x):
        out = self._sess.run([self._out], {self._in: x[None].astype(np.float32)})[0]
        return np.array(out).squeeze().astype(np.float32)

    def _infer_pt(self, x):
        with self._torch.no_grad():
            out = self._net(self._torch.tensor(x, dtype=self._torch.float32)).cpu().numpy()
        return np.array(out).squeeze().astype(np.float32)

    # ------------------------------------------------------------------ 观测
    def _observation_command(self):
        if not np.isfinite(self.cmd).all():
            raise ValueError('Nonfinite requested velocity command')
        if self.command_slew is not None and self.policy_step == self._command_last_step:
            return self.effective_cmd
        target = self.cmd
        if self.forward_start_phase and self.forward_start_phase.should_wait(self.policy_step, target, self.obs_raw):
            target = np.zeros_like(target)
        if self.forward_heading_hold:
            target = self.forward_heading_hold.apply(target, self.obs_raw[3:7])
        if self.command_slew is None:
            self.effective_cmd[:] = target
        else:
            target = np.clip(target, self.cmd_min, self.cmd_max)
            increment = self.command_slew * self.step_dt
            delta = target - self.effective_cmd
            # Snap on the last tick despite rounding in the float32 accumulation.
            reached = np.abs(delta) <= increment + np.finfo(np.float32).eps
            self.effective_cmd[:] = np.where(reached, target, self.effective_cmd + np.copysign(increment, delta))
            self._command_last_step = self.policy_step
        return self.effective_cmd

    def _forward_gait_phase(self, command):
        clock = self.gait_clock
        step = self.policy_step
        if self._phase_history is not self.hist or self._phase_step is None or step < self._phase_step:
            self._phase_anchor = 0.
            self._phase_step = step
            self._phase_history = self.hist
        self._phase_anchor = (self._phase_anchor + (step-self._phase_step)*self.step_dt/self._phase_period) % 1.
        self._phase_step = step
        lo, hi = clock['forward_range_mps']
        weight = np.clip((command[0]-lo)/(hi-lo), 0., 1.)
        for axis, key in [(1,'side_fade_mps'),(2,'yaw_fade_radps')]:
            lo, hi = clock[key]
            weight *= np.clip((hi-abs(command[axis]))/(hi-lo), 0., 1.)
        self._phase_period = clock['base_period_s'] + float(weight)*(clock['fast_forward_period_s']-clock['base_period_s'])
        return self._phase_anchor

    def _build_terms(self):
        """按 deploy.yaml 的 obs 顺序逐项构造观测 (仿真序), 每项乘该项 scale。"""
        command = self._observation_command()
        q_sim = self.obs_raw[7:19][self.real2sim]
        qd_sim = self.obs_raw[19:31][self.real2sim]
        phase = 0.0 if self.motion is not None else (self.policy_step * self.step_dt / self.gait_period) % 1.0
        if self.gait_clock is not None:
            phase = self._forward_gait_phase(command)
        # 仅改变相位观测；收步动作仍由策略决定。
        gait_flag = 1.0
        if self.gait_constant_zero:
            gait_flag = 0.
        elif self.gait_gate_by_cmd:
            moving = np.linalg.norm(command[:self.num_commands]) >= np.float32(self.gait_command_threshold)
            if self.gait_stop_transition_time > 0.0:
                # multi_task 重启时替换历史，步计数回退也视作新一轮。
                if self.hist is not self._gait_history or self.policy_step < self._gait_last_step:
                    self._gait_last_motion_time = -np.inf
                self._gait_history = self.hist
                self._gait_last_step = self.policy_step
                now = self.policy_step * self.step_dt
                if moving:
                    self._gait_last_motion_time = now
                gait_flag = np.clip(1.0 - (now - self._gait_last_motion_time)
                                    / self.gait_stop_transition_time, 0.0, 1.0)
            else:
                gait_flag = float(moving)
        feats = {
            "base_ang_vel": self.obs_raw[0:3],
            "projected_gravity": gravity_from_quat(self.obs_raw[3:7]),
            "velocity_commands": command[:self.num_commands],
            "joint_pos_rel": q_sim - self.default_sim,
            "joint_vel_rel": qd_sim,
            "last_action": self.last_action,
            "gait_phase": np.array([np.sin(2 * np.pi * phase) * gait_flag,
                                    np.cos(2 * np.pi * phase) * gait_flag], np.float32),
        }
        if self.motion is not None:
            feats.update(self.motion.features(self.obs_raw[3:7]))
        return [(np.clip(feats[n], *clip) if clip is not None else feats[n]).astype(np.float32) * scale
                for n, scale, clip in zip(self.obs_names, self.term_scales, self.term_clips)]

    def observation(self):
        value = self.hist.update(self._build_terms())
        if value.shape != (self.input_dim,) or not np.isfinite(value).all():
            raise ValueError('Invalid policy observation')
        return value

    def reset(self):
        if self.forward_start_phase:
            self.forward_start_phase.reset()
        if self.forward_heading_hold:
            self.forward_heading_hold.reference = None
        self.effective_cmd[:] = 0.
        self._command_last_step = None
        self.last_action[:] = 0.
        self.policy_step = 0
        self.hist = TermGroupedHistory(self.term_dims, self.history_lengths)
        self._gait_last_motion_time = -np.inf
        self._gait_last_step = -1

    def _target_from_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.num_actions,) or not np.isfinite(action).all():
            raise ValueError("策略输出维度错误或包含 NaN/Inf")
        if self.action_clip is not None:
            action = np.clip(action, -self.action_clip, self.action_clip)
        target = self.action_offset + action * self.action_scale
        if self.target_clip is not None:
            target = np.clip(target, self.target_clip[:, 0], self.target_clip[:, 1])
        if not np.isfinite(target).all():
            raise ValueError('Nonfinite joint target')
        self.last_action = action
        return target[self.sim2real].astype(np.float32)

    def _check_policy(self):
        x = self.hist.update(self._build_terms())
        for _ in range(3):
            self._target_from_action(self._infer(x))
        durations = []
        for _ in range(5):
            begin = time.monotonic()
            self._target_from_action(self._infer(x))
            durations.append(time.monotonic() - begin)
        self.last_action[:] = 0.
        self.hist = TermGroupedHistory(self.term_dims, self.history_lengths)
        print(f"[policy-check] {x.size}D → {self.num_actions}D；策略 {1/self.step_dt:g}Hz；"
              f"预热后推理最慢 {max(durations)*1000:.2f}ms")

