"""Unchanged Unitree PPO, with a separate pre-identification experiment name."""

from isaaclab.utils import configclass
from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class W1196PPORunnerCfg(BasePPORunnerCfg):
    seed = 42
    device = "cuda:0"
    experiment_name = "w1196_v1_pre_identification"
    run_name = "v1_seed42"
    logger = "tensorboard"
    resume = False
