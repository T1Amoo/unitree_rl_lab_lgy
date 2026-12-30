"""Validate the stopping rewards against actual Isaac sensors and reset behavior."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import mdp
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2_stop.body_env_cfg import W1196V2StopEnvCfg


def main():
    cfg, baseline = W1196V2StopEnvCfg(), W1196V2EnvCfg()
    assert baseline.observations.policy.gait_phase.params == {}
    assert cfg.scene.robot.to_dict() == baseline.scene.robot.to_dict()
    cfg.scene.num_envs = 4
    cfg.sim.device = args.device
    cfg.seed = 42
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 4
    env = gym.make("Unitree-W1196-Velocity-V2-Stop", cfg=cfg).unwrapped
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 705) and obs["critic"].shape == (4, 3735)
        command = env.command_manager.get_command("base_velocity")
        params = cfg.observations.policy.gait_phase.params
        env.episode_length_buf.zero_()
        command.zero_()
        torch.testing.assert_close(mdp.gait_phase_obs(env, **params), torch.zeros(4, 2, device=env.device))
        command[:, 2] = .01
        env.episode_length_buf[:] = 10
        torch.testing.assert_close(mdp.gait_phase_obs(env, **params).norm(dim=1), torch.ones(4, device=env.device))
        command.zero_()
        env.episode_length_buf[:] = 40
        torch.testing.assert_close(mdp.gait_phase_obs(env, **params).norm(dim=1), torch.full((4,), .5, device=env.device))
        for name in ("gait", "feet_clearance"):
            term = env.reward_manager.get_term_cfg(name)
            torch.testing.assert_close(term.func(env, **term.params), .5 * term.func(env, **dict(term.params, moving_only=False)))
        env.episode_length_buf[:] = 70
        torch.testing.assert_close(mdp.gait_phase_obs(env, **params), torch.zeros(4, 2, device=env.device), atol=1e-6, rtol=0)
        for name in ("gait", "feet_clearance", "base_height"):
            term = env.reward_manager.get_term_cfg(name)
            torch.testing.assert_close(term.func(env, **term.params), torch.zeros(4, device=env.device), atol=1e-6, rtol=0)
        term = env.reward_manager.get_term_cfg("standing_joint_pos")
        torch.testing.assert_close(term.func(env, **term.params), mdp.joint_deviation_l1(env))
        term = env.reward_manager.get_term_cfg("standing_joint_vel")
        torch.testing.assert_close(term.func(env, **term.params), mdp.joint_vel_l2(env))
        term = env.reward_manager.get_term_cfg("standing_feet_contact")
        forces = env.scene.sensors["contact_forces"].data.net_forces_w[:, term.params["sensor_cfg"].body_ids, 2]
        torch.testing.assert_close(term.func(env, **term.params), (forces > 1.).all(dim=1).float())
        env.reset()
        for _ in range(8):
            obs, reward, _, _, _ = env.step(torch.zeros((4, 12), device=env.device))
            assert torch.isfinite(reward).all() and all(torch.isfinite(x).all() for x in obs.values())
        result = {"passed": True, "num_envs": 4, "reward_terms": len(env.reward_manager.active_terms),
                  "actor_dim": 705, "critic_dim": 3735, "phase_and_reward_fade": "0 / 0.5 / 1 verified",
                  "standing_objectives": "joint pose, velocity, bilateral contact verified",
                  "baseline_cfg_unmodified": True}
        path = Path(__file__).resolve().parents[2] / "reports/w1196_v2_stop/reward_check.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        env.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
else:
    sys.stdout.flush()
    app.close()
