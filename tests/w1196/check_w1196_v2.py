"""Exercise the V2 rough task, reset contract, symmetry, PPO and export."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--report", default="reports/w1196_v2/runtime_check.json")
parser.add_argument("--output", default="logs/w1196_v2_validation")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
app = launcher.app

import gymnasium as gym
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
import unitree_rl_lab.tasks
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_CFG
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.agents import W1196V2PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.symmetry import compute_symmetric_states

ROOT = Path(__file__).resolve().parents[2]


def main():
    torch.set_num_threads(4)
    cfg = W1196V2EnvCfg()
    agent = W1196V2PPORunnerCfg()
    assert cfg.scene.num_envs == 4096
    assert cfg.scene.robot.to_dict() == W1196_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot").to_dict()
    assert cfg.actions.JointPositionAction.class_type.__name__ == "JointPositionAction"
    assert not hasattr(cfg.events, "joint_zero_bias")
    assert cfg.observations.policy.joint_pos_rel.func.__name__ == "joint_pos_rel"
    assert cfg.commands.base_velocity.ranges.to_dict() == cfg.commands.base_velocity.limit_ranges.to_dict()
    assert cfg.commands.base_velocity.ranges.ang_vel_z == (-1., 1.)
    assert cfg.gait.period == .6 and agent.clip_actions == 5.
    assert agent.algorithm.symmetry_cfg.use_data_augmentation and agent.algorithm.symmetry_cfg.use_mirror_loss
    assert not any(name.startswith("legs_rl_lab") for name in sys.modules)
    # The existing V1 files, including its actuator asset, must remain byte-identical.
    manifest = json.loads((ROOT / "reports/w1196_v1/manifest.json").read_text())
    for relative, expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    # Compare ported function bodies to the pinned local reference when available.
    reference = ROOT.parent / "legs_rl_lab/source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task"
    port = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2"
    parity_count = 0
    if reference.exists():
        for relative in ("mdp/rewards.py", "mdp/observations.py", "mdp/curriculums.py", "mdp/terminations.py", "mdp/gait.py", "mdp/symmetry.py"):
            originals = {n.name: n for n in ast.parse((reference / relative).read_text()).body if isinstance(n, ast.FunctionDef)}
            for node in ast.parse((port / relative).read_text()).body:
                if isinstance(node, ast.FunctionDef):
                    assert ast.dump(node) == ast.dump(originals[node.name]), (relative, node.name)
                    parity_count += 1
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene.num_envs = 32
    cfg.scene.terrain.terrain_generator.num_rows = 4
    cfg.scene.terrain.terrain_generator.num_cols = 5
    env = gym.make("Unitree-W1196-Velocity-V2", cfg=cfg)
    wrapped = CheckedRslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        raw = env.unwrapped
        obs = wrapped.get_observations()
        assert obs["policy"].shape == (32, 705) and obs["critic"].shape == (32, 3735)
        assert len(raw.reward_manager.active_terms) == 27
        assert not hasattr(raw, "_joint_zero_bias")
        for name, expected in W1196_CFG.actuators.items():
            actual = raw.scene["robot"].actuators[name]
            assert type(actual).__name__ == "ImplicitActuator"
            assert actual.cfg.to_dict() == expected.to_dict()
        # Verify episode-local second-difference state, including partial reset.
        term = raw.reward_manager.get_term_cfg("action_acc").func
        term.previous_previous.fill_(1.)
        ids = torch.tensor([0, 2], device=raw.device)
        raw._reset_idx(ids)
        assert torch.count_nonzero(term.previous_previous[ids]) == 0
        assert torch.all(term.previous_previous[1] == 1.)
        term.reset()
        assert torch.count_nonzero(term.previous_previous) == 0
        actions = torch.randn(32, 12, device=raw.device)
        augmented_obs, augmented_actions = compute_symmetric_states(obs=obs, actions=actions)
        twice_obs, twice_actions = compute_symmetric_states(obs=augmented_obs[32:], actions=augmented_actions[32:])
        for key in obs.keys():
            torch.testing.assert_close(twice_obs[key][32:], obs[key], rtol=0, atol=0)
        torch.testing.assert_close(twice_actions[32:], actions, rtol=0, atol=0)
        # Check the action bound at the environment boundary, not only the config.
        wrapped.step(torch.full((32, 12), 10., device=raw.device))
        assert raw.action_manager.action.abs().max() <= 5.
        raw.reset()
        for _ in range(60):
            obs, reward, done, extra = wrapped.step(torch.zeros((32, 12), device=raw.device))
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        dump_yaml(str(output / "params/env.yaml"), cfg)
        dump_yaml(str(output / "params/agent.yaml"), agent)
        export_deploy_cfg(raw, output, policy_action_clip=agent.clip_actions)
        deploy = yaml.safe_load((output / "params/deploy.yaml").read_text())
        assert deploy["gait_period"] == .6 and deploy["policy_action_clip"] == 5.
        assert all(v["torque_model"] == "implicit_pd" and v["delay"] == [0, 0] for v in deploy["actuators"].values())
        assert sum(len(v["scale"]) * v["history_length"] for v in deploy["observations"].values()) == 705
        agent.device = args.device
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=str(output), device=args.device)
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)
        policy = runner.alg.policy
        assert all(torch.isfinite(p).all() for p in policy.parameters())
        runner.save(str(output / "model_0.pt"))
        export_policy_as_jit(policy, None, str(output / "exported"))
        export_policy_as_onnx(policy, str(output / "exported"), None)
        sample = torch.randn(8, 705)
        jit = torch.jit.load(str(output / "exported/policy.pt"))
        with torch.inference_mode():
            expected = policy.actor(sample.to(args.device)).cpu()
            torch.testing.assert_close(jit(sample), expected, rtol=1e-4, atol=1e-5)
        import onnx
        from onnx.reference import ReferenceEvaluator
        model = onnx.load(str(output / "exported/policy.onnx"))
        onnx.checker.check_model(model)
        session = ReferenceEvaluator(model)
        result_onnx = session.run(None, {model.graph.input[0].name: sample.numpy()})[0]
        torch.testing.assert_close(torch.from_numpy(result_onnx), expected, rtol=1e-4, atol=1e-5)
        result = {"passed": True, "task": "Unitree-W1196-Velocity-V2", "num_envs": 32,
                  "training_num_envs": 4096, "actor_dim": 705, "critic_dim": 3735, "reward_terms": 27,
                  "actuators_identical_to_v1": True, "encoder_bias": False, "reset_contract": "passed",
                  "mirroring": "passed", "ported_function_parity_count": parity_count,
                  "rough_rollout_steps": 60, "ppo_updates": 1, "jit_and_onnx_parity": "passed",
                  "output": str(output), "device": args.device}
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + "\n")
        print("PASS W1196 V2 " + json.dumps(result), flush=True)
    finally:
        env.close()


try:
    main()
except Exception:
    traceback.print_exc()
    os._exit(1)
else:
    app.close()
