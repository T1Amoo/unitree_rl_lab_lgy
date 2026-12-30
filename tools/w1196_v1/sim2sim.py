"""Replay the standard Unitree W1196 policy in the supplied MuJoCo XML.

Training artifacts define names, observation history, scales, PD and limits.
No Isaac application or legs_rl_lab package is imported. Native MuJoCo PD
servos approximate the training implicit drive; PhysX hard velocity caps and
contact solvers are not identical to MuJoCo and are reported explicitly.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
import hashlib
import io
import json
from pathlib import Path
import queue
import re
import time

import mujoco
import numpy as np
import torch
import yaml
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196"


class ArtifactLoader(yaml.SafeLoader):
    """Only allow the two inert Python tags emitted by Isaac's config dumper."""


ArtifactLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
ArtifactLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice", lambda loader, node: slice(*loader.construct_sequence(node)))


def read_yaml(path):
    return yaml.load(Path(path).read_text(), Loader=ArtifactLoader)


def choose_checkpoint():
    runs = sorted((ROOT / "logs/rsl_rl/w1196_v1_pre_identification").glob("*_v1_seed42"))
    for run in reversed(runs):
        candidates = list(run.glob("model_*.pt"))
        if candidates:
            return max(candidates, key=lambda p: int(p.stem.split("_")[-1]))
    raise FileNotFoundError("Download a W1196 checkpoint into logs/rsl_rl first")


def expand_parameter(value, names, default=0.0):
    if value is None:
        return np.full(len(names), default)
    if isinstance(value, dict):
        result = []
        for name in names:
            matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous parameter for {name}: {value}")
            result.append(matches[0])
        return np.asarray(result, dtype=float)
    return np.full(len(names), value, dtype=float)


class ObservationHistory:
    """Isaac concatenates each term's oldest-to-newest frames, then the terms."""

    def __init__(self, terms):
        self.terms = terms
        self.buffers = {name: deque(maxlen=cfg["history_length"]) for name, cfg in terms.items()}

    def reset(self):
        for buffer in self.buffers.values():
            buffer.clear()

    def append(self, values):
        result = []
        for name, cfg in self.terms.items():
            value = np.asarray(values[name], dtype=np.float32)
            if cfg["clip"] is not None:
                value = np.clip(value, *cfg["clip"])
            value = value * np.asarray(cfg["scale"], dtype=np.float32)
            buffer = self.buffers[name]
            if not buffer:
                buffer.extend(value.copy() for _ in range(buffer.maxlen))
            else:
                buffer.append(value.copy())
            result.append(np.asarray(buffer).reshape(-1))
        return np.concatenate(result).astype(np.float32)


class Replay:
    def __init__(self, checkpoint, xml, command, device="cpu"):
        self.checkpoint = Path(checkpoint).resolve()
        self.xml = Path(xml).resolve()
        self.run_dir = self.checkpoint.parent
        self.deploy = read_yaml(self.run_dir / "params/deploy.yaml")
        self.env = read_yaml(self.run_dir / "params/env.yaml")
        self.agent = read_yaml(self.run_dir / "params/agent.yaml")
        self.device = device
        self.command = np.asarray(command, dtype=float)
        robot = self.env["scene"]["robot"]
        self.sdk_names = robot["joint_sdk_names"]
        self.policy_to_sdk = np.asarray(self.deploy["joint_ids_map"], dtype=int)
        assert sorted(self.policy_to_sdk.tolist()) == list(range(12))
        self.policy_names = [self.sdk_names[i] for i in self.policy_to_sdk]
        self.default = np.asarray(self.deploy["default_joint_pos"], dtype=float)
        action_cfg = self.deploy["actions"]["JointPositionAction"]
        self.scale = np.asarray(action_cfg["scale"], dtype=float)
        self.offset = np.asarray(action_cfg["offset"], dtype=float)
        self.action_clip = self.agent.get("clip_actions")
        assert action_cfg["joint_ids"] is None and action_cfg["clip"] is None
        self.history = ObservationHistory(self.deploy["observations"])
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.model.opt.timestep = float(self.env["sim"]["dt"])
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.decimation = int(self.env["decimation"])
        self.step_dt = self.decimation * self.model.opt.timestep
        assert abs(self.step_dt - self.deploy["step_dt"]) < 1e-9
        self.base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.joint_ids = np.array([self.model.joint(name).id for name in self.policy_names])
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.dof_ids = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([np.flatnonzero(self.model.actuator_trnid[:, 0] == jid).item() for jid in self.joint_ids])
        self.kp = np.asarray(self.deploy["stiffness"])[self.policy_to_sdk]
        self.kd = np.asarray(self.deploy["damping"])[self.policy_to_sdk]
        self.limits = np.zeros(12)
        self.velocity_limits = np.zeros(12)
        coverage = np.zeros(12, dtype=int)
        for cfg in robot["actuators"].values():
            assert cfg["class_type"].endswith(":ImplicitActuator"), cfg["class_type"]
            ids = np.array([i for i, name in enumerate(self.policy_names)
                            if any(re.fullmatch(pattern, name) for pattern in cfg["joint_names_expr"])])
            names = [self.policy_names[i] for i in ids]
            coverage[ids] += 1
            np.testing.assert_allclose(self.kp[ids], expand_parameter(cfg["stiffness"], names))
            np.testing.assert_allclose(self.kd[ids], expand_parameter(cfg["damping"], names))
            self.limits[ids] = expand_parameter(cfg["effort_limit_sim"], names)
            self.velocity_limits[ids] = expand_parameter(cfg["velocity_limit_sim"], names)
            self.model.dof_armature[self.dof_ids[ids]] = expand_parameter(cfg["armature"], names)
            # Isaac Sim >=5 uses joint friction efforts. Here static==dynamic.
            friction = expand_parameter(cfg["friction"], names)
            dynamic = expand_parameter(cfg["dynamic_friction"], names)
            np.testing.assert_allclose(friction, dynamic)
            self.model.dof_frictionloss[self.dof_ids[ids]] = friction
            self.model.dof_damping[self.dof_ids[ids]] = expand_parameter(cfg["viscous_friction"], names)
        assert np.all(coverage == 1)
        # Native affine position servos: tau = Kp*(target-q) - Kd*qdot.
        self.model.actuator_gaintype[self.actuator_ids] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_biastype[self.actuator_ids] = mujoco.mjtBias.mjBIAS_AFFINE
        self.model.actuator_gainprm[self.actuator_ids] = 0.0
        self.model.actuator_biasprm[self.actuator_ids] = 0.0
        self.model.actuator_gainprm[self.actuator_ids, 0] = self.kp
        self.model.actuator_biasprm[self.actuator_ids, 1] = -self.kp
        self.model.actuator_biasprm[self.actuator_ids, 2] = -self.kd
        self.model.actuator_ctrllimited[self.actuator_ids] = False
        self.model.actuator_forcelimited[self.actuator_ids] = True
        self.model.actuator_forcerange[self.actuator_ids] = np.column_stack((-self.limits, self.limits))
        self.data = mujoco.MjData(self.model)
        self.obs_dim = sum(len(v["scale"]) * v["history_length"] for v in self.deploy["observations"].values())
        assert self.obs_dim == 225
        checkpoint_data = torch.load(self.checkpoint, map_location=device, weights_only=False)
        policy_cfg = dict(self.agent["policy"])
        policy_cfg.pop("class_name")
        assert not policy_cfg["actor_obs_normalization"]
        observations = TensorDict({"policy": torch.zeros(1, self.obs_dim, device=device),
                                   "critic": torch.zeros(1, 240, device=device)}, batch_size=[1])
        with contextlib.redirect_stdout(io.StringIO()):
            network = ActorCritic(observations, self.agent["obs_groups"], 12, **policy_cfg).to(device)
        network.load_state_dict(checkpoint_data["model_state_dict"], strict=True)
        assert all(torch.isfinite(t).all() for t in network.state_dict().values())
        self.policy = network.actor.eval()
        self.iteration = checkpoint_data["iter"]
        self.initial = robot["init_state"]
        self.rows = []
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = self.initial["pos"]
        self.data.qpos[3:7] = self.initial["rot"]
        self.data.qpos[self.qpos_ids] = self.default
        self.data.ctrl[self.actuator_ids] = self.default
        self.action = np.zeros(12, dtype=np.float32)
        self.history.reset()
        self.fallen = False
        self.rows = []
        mujoco.mj_forward(self.model, self.data)

    def observation(self):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base_id, velocity, 1)
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        values = {"base_ang_vel": velocity[:3], "projected_gravity": rotation.T @ np.array([0., 0., -1.]),
                  "velocity_commands": self.command, "joint_pos_rel": self.data.qpos[self.qpos_ids] - self.default,
                  "joint_vel_rel": self.data.qvel[self.dof_ids], "last_action": self.action}
        return self.history.append(values)

    def step(self):
        obs = self.observation()
        assert np.isfinite(obs).all()
        with torch.inference_mode():
            action = self.policy(torch.from_numpy(obs).to(self.device).unsqueeze(0))[0].cpu().numpy()
        if self.action_clip is not None:
            action = np.clip(action, -self.action_clip, self.action_clip)
        assert np.isfinite(action).all()
        self.action = action
        target = self.offset + self.scale * action
        self.data.ctrl[self.actuator_ids] = target
        previous_time = self.data.time
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        assert self.data.time > previous_time and np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        tilt = np.arccos(np.clip(rotation[2, 2], -1., 1.))
        z = self.data.xpos[self.base_id, 2]
        self.fallen = bool(z < 0.2 or tilt > 0.8)
        world_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base_id, world_velocity, 0)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx, vy = world_velocity[3:5]
        self.rows.append([float(self.data.time), *self.data.xpos[self.base_id], tilt,
                          cy * vx + sy * vy, -sy * vx + cy * vy, world_velocity[2],
                          *self.command, np.max(np.abs(self.data.qvel[self.dof_ids])),
                          np.mean(np.abs(self.data.qvel[self.dof_ids]) > self.velocity_limits),
                          np.mean(np.abs(self.data.actuator_force[self.actuator_ids]) >= self.limits * .99)])

    def export_actor(self):
        directory = self.run_dir / "exported" / self.checkpoint.stem
        directory.mkdir(parents=True, exist_ok=True)
        example = torch.zeros(1, self.obs_dim, device=self.device)
        traced = torch.jit.trace(self.policy, example)
        sample = torch.randn(8, self.obs_dim, device=self.device)
        with torch.inference_mode():
            torch.testing.assert_close(traced(sample), self.policy(sample))
        traced.save(str(directory / "policy.pt"))
        return directory / "policy.pt"

    def report(self):
        rows = np.asarray(self.rows)
        steady = rows[rows[:, 0] >= min(2., self.data.time / 2)] if len(rows) else rows
        return {"checkpoint": str(self.checkpoint), "sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
                "iteration": self.iteration, "xml": str(self.xml), "mujoco_version": mujoco.__version__,
                "sim_seconds": self.data.time, "fallen": self.fallen, "finite_state": bool(np.isfinite(self.data.qpos).all()),
                "physics_dt": self.model.opt.timestep, "policy_dt": self.step_dt, "observation_dim": self.obs_dim,
                "policy_joint_names": self.policy_names, "kp": self.kp.tolist(), "kd": self.kd.tolist(),
                "effort_limits": self.limits.tolist(), "mass_kg": float(self.model.body_mass.sum()),
                "base_height_min_m": float(rows[:, 3].min()) if len(rows) else None,
                "max_tilt_rad": float(rows[:, 4].max()) if len(rows) else None,
                "mean_velocity_yaw_frame": steady[:, 5:8].mean(axis=0).tolist() if len(steady) else None,
                "command": self.command.tolist(), "final_position": self.data.xpos[self.base_id].tolist(),
                "joint_speed_exceedance_fraction": float(rows[:, 12].mean()) if len(rows) else None,
                "torque_saturation_fraction": float(rows[:, 13].mean()) if len(rows) else None,
                "limitations": ["MuJoCo native PD/contact solver differs from PhysX implicit drives",
                                "PhysX hard joint velocity caps are monitored, not implemented by editing MuJoCo state",
                                "Nominal parameters; no training-domain randomization or observation noise",
                                "Only foot collision geometries exist in the supplied model"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--xml", type=Path, default=ASSET / "w1196_scene.xml")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, help="Simulation seconds; default 30 headless, unlimited with viewer")
    parser.add_argument("--vx", type=float, default=.2)
    parser.add_argument("--vy", type=float, default=0.)
    parser.add_argument("--yaw", type=float, default=0.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    duration = args.duration if args.duration is not None else (30.0 if args.headless else float("inf"))
    torch.set_num_threads(1)
    replay = Replay(args.checkpoint or choose_checkpoint(), args.xml, [args.vx, args.vy, args.yaw], args.device)
    if not -.3 <= args.vx <= .5 or abs(args.vy) > .3 or abs(args.yaw) > .2:
        raise ValueError("Command outside deployment config limits: vx [-.3,.5], vy ±.3, yaw ±.2")
    if args.export:
        print("Exported:", replay.export_actor(), flush=True)
    print(f"W1196 checkpoint={replay.iteration}; 225 observations -> 12 actions; 200 Hz physics / 50 Hz policy", flush=True)
    print("W/S forward/back; A/D lateral; Q/E turn; X stop; R reset; P pause. Close window to exit.", flush=True)
    viewer = None
    keys = queue.SimpleQueue()
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(replay.model, replay.data, key_callback=keys.put,
                                             show_left_ui=False, show_right_ui=False)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = replay.base_id
            viewer.cam.distance = 1.7
            viewer.cam.elevation = -15
            viewer.cam.azimuth = 130
            viewer.opt.geomgroup[3] = False
    paused = False
    last_print = -1
    try:
        while (viewer is None or viewer.is_running()) and replay.data.time < duration:
            wall_start = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key == ord("R"):
                    replay.reset()
                    paused = False
                elif key == ord("P"):
                    paused = not paused
                elif key == ord("X"):
                    replay.command[:] = 0
                else:
                    bindings = {ord("W"): (0, .05), ord("S"): (0, -.05), ord("A"): (1, .05),
                                ord("D"): (1, -.05), ord("Q"): (2, .05), ord("E"): (2, -.05)}
                    if key in bindings:
                        axis, delta = bindings[key]
                        replay.command[axis] += delta
                        replay.command[:] = np.clip(replay.command, [-.3, -.3, -.2], [.5, .3, .2])
            if not paused and not replay.fallen:
                replay.step()
            if viewer:
                if hasattr(viewer, "set_texts"):
                    status = "FALL - R to reset" if replay.fallen else "PAUSED" if paused else "RUNNING"
                    viewer.set_texts((None, None, "W1196 V1 | MuJoCo XML\nCheckpoint / time\nCommand vx / vy / yaw\nStatus\nKeys",
                                      f"\n{replay.iteration} / {replay.data.time:.1f}s\n{replay.command[0]:+.2f} / {replay.command[1]:+.2f} / {replay.command[2]:+.2f}\n{status}\nW/S A/D Q/E | X stop | R reset | P pause"))
                viewer.sync()
                time.sleep(max(0., replay.step_dt - (time.monotonic() - wall_start)))
            elif replay.fallen:
                break
            if int(replay.data.time) // 5 != last_print:
                last_print = int(replay.data.time) // 5
                print(f"t={replay.data.time:.2f} z={replay.data.xpos[replay.base_id, 2]:.3f} command={replay.command.tolist()} fallen={replay.fallen}", flush=True)
    finally:
        if viewer:
            viewer.close()
        report = replay.report()
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
            np.savez_compressed(args.report.with_suffix(".npz"), samples=np.asarray(replay.rows),
                                columns=np.array(["time", "x", "y", "z", "tilt", "vx", "vy", "yaw_rate", "cmd_vx", "cmd_vy", "cmd_yaw", "max_joint_speed", "speed_exceedance_fraction", "torque_saturation_fraction"]))
        print(json.dumps(report, indent=2), flush=True)
    if args.headless and replay.fallen:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
