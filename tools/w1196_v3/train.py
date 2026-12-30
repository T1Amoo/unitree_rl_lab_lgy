"""Train V3 from scratch. This entry point intentionally has no resume option."""

import argparse
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=50000)
parser.add_argument("--run_name", default="v3_scratch_seed42")
parser.add_argument("--log_root", type=Path, default=Path("logs/rsl_rl/w1196_v3_stand_walk_implicit"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.max_iterations < 1 or args.num_envs < 1:
    parser.error("Positive environment and update counts required")
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2_stop.body_env_cfg import W1196V2StopEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3.agents import W1196V3PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3.body_env_cfg import W1196V3EnvCfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    cfg, stop, original = W1196V3EnvCfg(), W1196V2StopEnvCfg(), W1196V2EnvCfg()
    agent = W1196V3PPORunnerCfg()
    assert cfg.to_dict() == stop.to_dict(), "V3 must keep the requested stop-task configuration"
    for name in ("scene", "actions", "events", "terminations", "curriculum", "gait", "sim"):
        assert getattr(cfg, name).to_dict() == getattr(original, name).to_dict(), name
    assert cfg.scene.num_envs == 4096
    assert not hasattr(cfg.events, "joint_zero_bias")
    assert all(c.class_type.__name__ == "ImplicitActuator" for c in cfg.scene.robot.actuators.values())
    assert agent.resume is False and agent.load_run == "" and agent.load_checkpoint == ""
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    agent.max_iterations = args.max_iterations
    agent.run_name = args.run_name
    if args.num_envs < 4096:
        cfg.scene.terrain.terrain_generator.num_rows = 4
        cfg.scene.terrain.terrain_generator.num_cols = 5
    run = args.log_root.resolve() / (datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name)
    run.mkdir(parents=True, exist_ok=False)
    print(f"[INFO] V3 scratch run: {run}", flush=True)
    env = gym.make("Unitree-W1196-Velocity-V3", cfg=cfg)
    wrapped = CheckedRslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        obs = wrapped.get_observations()
        assert obs["policy"].shape == (args.num_envs, 705)
        assert obs["critic"].shape == (args.num_envs, 3735)
        assert len(env.unwrapped.reward_manager.active_terms) == 30
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=str(run), device=agent.device)
        assert runner.current_learning_iteration == 0
        assert not runner.alg.optimizer.state_dict()["state"], "Optimizer must be fresh"
        assert runner.alg.learning_rate == agent.algorithm.learning_rate
        assert all(group["lr"] == agent.algorithm.learning_rate for group in runner.alg.optimizer.param_groups)
        assert torch.allclose(runner.alg.policy.std, torch.full_like(runner.alg.policy.std, agent.policy.init_noise_std))
        initial_hash = model_hash(runner.alg.policy)
        # RSL initializes its logger inside learn(); save the untouched state directly.
        torch.save({"model_state_dict": runner.alg.policy.state_dict(),
                    "optimizer_state_dict": runner.alg.optimizer.state_dict(), "iter": 0,
                    "infos": {"phase": "before_first_update"}}, run / "initial_state.pt")
        provenance = {
            "task": "Unitree-W1196-Velocity-V3", "experiment_name": agent.experiment_name,
            "initialization": "random", "loaded_checkpoint": None, "resume": False,
            "initial_iteration": 0, "optimizer_state_entries_at_start": 0,
            "initial_learning_rate": runner.alg.learning_rate,
            "initial_action_noise_std": agent.policy.init_noise_std,
            "initial_model_sha256": initial_hash, "seed": args.seed,
            "num_envs": args.num_envs, "target_updates": args.max_iterations,
            "standing_command_probability": cfg.commands.base_velocity.rel_standing_envs,
            "command_threshold": cfg.command_threshold, "stop_transition_time": cfg.stop_transition_time,
            "actuators": "original V2 ImplicitActuator unchanged", "encoder_zero_bias": False,
            "environment_identical_to_v2_stop": True,
        }
        dump_yaml(str(run / "params/env.yaml"), cfg)
        dump_yaml(str(run / "params/agent.yaml"), agent)
        export_deploy_cfg(env.unwrapped, str(run), policy_action_clip=agent.clip_actions)
        for cls, name in ((type(cfg), "body_env_cfg.py"), (type(stop), "body_env_cfg_stop.py"),
                          (type(original), "body_env_cfg_v2_base.py"), (type(agent), "agents.py")):
            shutil.copy2(inspect.getfile(cls), run / "params" / name)
        (run / "scratch_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print("[VERIFIED V3 SCRATCH] " + json.dumps(provenance), flush=True)
        runner.add_git_repo_to_log(__file__)
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
        assert runner.current_learning_iteration + 1 == args.max_iterations
        assert all(torch.isfinite(tensor).all() for tensor in runner.alg.policy.state_dict().values())
        assert model_hash(runner.alg.policy) != initial_hash
        if runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
        print(f"[COMPLETED] V3 updates {args.max_iterations}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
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
