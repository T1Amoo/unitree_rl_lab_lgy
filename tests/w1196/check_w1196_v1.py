"""Headless nominal contact and runtime-contract check for the W1196 V1 asset.

Run in biped: python tests/check_w1196_v1.py --headless --device cuda:0
This is a PD support check, not evidence of a trained walking controller.
"""

import argparse
import json
import os
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--report", default="reports/w1196_v1/runtime_check.json")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
app = launcher.app

import gymnasium as gym
import torch

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import (
    W1196_FEET_WIDTH,
    W1196_FOOT_HEIGHT_OFFSET,
    W1196_NOMINAL_BASE_HEIGHT,
)
from unitree_rl_lab.tasks.locomotion.robots.w1196.velocity_env_cfg import W1196EnvCfg


def main():
    cfg = W1196EnvCfg()
    import importlib
    import sys
    baseline = importlib.import_module("unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg").RobotEnvCfg()
    assert not any(name.startswith("legs_rl_lab") for name in sys.modules)
    assert cfg.commands.base_velocity.limit_ranges.lin_vel_x == (-0.3, 0.5)
    assert cfg.observations.to_dict() == baseline.observations.to_dict()
    assert cfg.curriculum.to_dict() == baseline.curriculum.to_dict()
    assert cfg.scene.terrain.terrain_generator.to_dict() == baseline.scene.terrain.terrain_generator.to_dict()
    for name, original in vars(baseline.rewards).items():
        if name.startswith("_") or name in ("joint_deviation_arms", "joint_deviation_waists"):
            continue
        if hasattr(original, "func"):
            current = getattr(cfg.rewards, name)
            assert current.func is original.func and current.weight == original.weight, name
    for name in ("physics_material", "reset_base", "reset_robot_joints", "push_robot"):
        assert getattr(cfg.events, name).to_dict() == getattr(baseline.events, name).to_dict()
    cfg.seed = 42
    cfg.scene.num_envs = 4
    cfg.sim.device = args.device
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.terrain_levels = None
    cfg.observations.policy.enable_corruption = False
    for name in ("physics_material", "add_base_mass", "push_robot"):
        setattr(cfg.events, name, None)
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env = gym.make("Unitree-W1196-Velocity", cfg=cfg).unwrapped
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        assert obs["policy"].shape == (4, 225)
        assert obs["critic"].shape == (4, 240)
        for index in range(1, 7):
            assert set(robot.joint_names[2 * index - 2:2 * index]) == {
                f"joint_R{index}", f"joint_L{index}"
            }, robot.joint_names
        feet = ["Link_R6", "Link_L6"]
        feet_ids, _ = robot.find_bodies(feet, preserve_order=True)
        feet_pos = robot.data.body_pos_w[:, feet_ids]
        width = feet_pos[:, 1, 1] - feet_pos[:, 0, 1]
        height = robot.data.root_pos_w[:, 2] - feet_pos[:, :, 2].mean(dim=1) + W1196_FOOT_HEIGHT_OFFSET
        torch.testing.assert_close(width, torch.full_like(width, W1196_FEET_WIDTH), rtol=0, atol=1e-4)
        torch.testing.assert_close(height, torch.full_like(height, W1196_NOMINAL_BASE_HEIGHT), rtol=0, atol=1e-4)
        for name, kp, kd, effort, speed in (("legs", 300., 5., 26., 6.), ("ankle_roll", 50., 1., 5.8, 29.)):
            actuator = robot.actuators[name]
            for attr, expected in (("stiffness", kp), ("damping", kd), ("effort_limit", effort),
                                   ("effort_limit_sim", effort), ("velocity_limit", speed),
                                   ("velocity_limit_sim", speed)):
                values = getattr(actuator, attr)
                torch.testing.assert_close(values, torch.full_like(values, expected))
            assert type(actuator).__name__ == "ImplicitActuator"
        sensor = env.scene.sensors["contact_forces"]
        sensor_ids = [sensor.body_names.index(name) for name in feet]
        support = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        minimum_height = torch.full((env.num_envs,), float("inf"), device=env.device)
        for _ in range(round(1.0 / env.step_dt)):
            obs, reward, terminated, truncated, _ = env.step(torch.zeros((4, 12), device=env.device))
            assert not (terminated | truncated).any(), "Nominal PD robot fell/reset"
            assert torch.isfinite(reward).all()
            assert all(torch.isfinite(value).all() for value in obs.values())
            minimum_height = torch.minimum(minimum_height, robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2])
            support |= sensor.data.net_forces_w[:, sensor_ids, 2].sum(dim=1) > 5.0
        assert support.all(), "Feet did not support the robot"
        assert minimum_height.min() > W1196_NOMINAL_BASE_HEIGHT - 0.15
        result = {
            "passed": True, "device": env.device, "num_envs": 4,
            "physics_steps": 200, "policy_steps": 50,
            "joint_order": robot.joint_names, "observation_shapes": {k: list(v.shape) for k, v in obs.items()},
            "nominal_width_m": width.cpu().tolist(), "nominal_base_height_m": height.cpu().tolist(),
            "minimum_base_height_m": minimum_height.cpu().tolist(),
            "support_seen": support.cpu().tolist(),
            "scope": "nominal plane PD contact, runtime joint order, actuator limits, finite observations/rewards",
        }
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + "\n")
        print("PASS W1196 V1 " + json.dumps(result), flush=True)
    finally:
        env.close()


try:
    main()
except Exception:
    traceback.print_exc()
    os._exit(1)  # Kit shutdown must not mask a failed assertion.
else:
    app.close()
