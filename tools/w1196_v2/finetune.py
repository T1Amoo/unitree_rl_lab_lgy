"""Continue V2's iteration sequence with soft stopping objectives."""

import argparse
import datetime
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--checkpoint_iteration", type=int, default=9000)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=50000,
                    help="Exclusive global iteration limit, including the original V2 training.")
parser.add_argument("--run_name", default="v2_stop_from9000_seed42")
parser.add_argument("--log_root", type=Path, default=Path("logs/rsl_rl/w1196_v2_colleague_implicit"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint.is_file() or args.max_iterations <= args.checkpoint_iteration + 1:
    parser.error("Need an existing checkpoint and at least one remaining iteration")
launcher = AppLauncher(args)
app = launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.agents import W1196V2PPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2_stop.body_env_cfg import W1196V2StopEnvCfg
from finetune_state import restore

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    cfg, baseline, agent = W1196V2StopEnvCfg(), W1196V2EnvCfg(), W1196V2PPORunnerCfg()
    # The task change is confined to stopping rewards, gait observation gating and command scheduling.
    for name in ("scene", "actions", "events", "terminations", "curriculum", "gait", "sim"):
        assert getattr(cfg, name).to_dict() == getattr(baseline, name).to_dict(), name
    assert cfg.scene.num_envs == 4096
    assert not hasattr(cfg.events, "joint_zero_bias")
    assert all(c.class_type.__name__ == "ImplicitActuator" for c in cfg.scene.robot.actuators.values())
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    agent.run_name = args.run_name
    agent.max_iterations = args.max_iterations
    agent.resume = True
    agent.load_run = args.checkpoint.parent.name
    agent.load_checkpoint = args.checkpoint.name
    if args.num_envs < 4096:
        cfg.scene.terrain.terrain_generator.num_rows = 4
        cfg.scene.terrain.terrain_generator.num_cols = 5
    run = args.log_root.resolve() / (datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name)
    run.mkdir(parents=True, exist_ok=False)
    print(f"[INFO] V2 fine-tune run: {run}", flush=True)
    env = gym.make("Unitree-W1196-Velocity-V2-Stop", cfg=cfg)
    wrapped = CheckedRslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        obs = wrapped.get_observations()
        assert obs["policy"].shape == (args.num_envs, 705)
        assert obs["critic"].shape == (args.num_envs, 3735)
        assert len(env.unwrapped.reward_manager.active_terms) == 30
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=str(run), device=agent.device)
        provenance = restore(runner, args.checkpoint, args.checkpoint_iteration)
        provenance.update(task="Unitree-W1196-Velocity-V2-Stop", num_envs=args.num_envs,
                          experiment_name=agent.experiment_name, target_global_iterations=args.max_iterations,
                          remaining_updates=args.max_iterations-runner.current_learning_iteration,
                          encoder_zero_bias=False, actuators="original V2 ImplicitActuator unchanged",
                          command_threshold=cfg.command_threshold, stop_transition_time=cfg.stop_transition_time)
        dump_yaml(str(run / "params/env.yaml"), cfg)
        dump_yaml(str(run / "params/agent.yaml"), agent)
        export_deploy_cfg(env.unwrapped, str(run), policy_action_clip=agent.clip_actions)
        for cls, name in ((type(cfg), "body_env_cfg.py"), (type(baseline), "body_env_cfg_v2_base.py")):
            shutil.copy2(inspect.getfile(cls), run / "params" / name)
        (run / "finetune_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print("[VERIFIED V2 RESTORE] " + json.dumps(provenance), flush=True)
        runner.add_git_repo_to_log(__file__)
        runner.learn(num_learning_iterations=provenance["remaining_updates"], init_at_random_ep_len=True)
        if runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
        print(f"[COMPLETED] V2 global iteration {runner.current_learning_iteration}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # SimulationApp.close() exits the process: report failures before calling it.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush()
        sys.stderr.flush()
        app.close()
