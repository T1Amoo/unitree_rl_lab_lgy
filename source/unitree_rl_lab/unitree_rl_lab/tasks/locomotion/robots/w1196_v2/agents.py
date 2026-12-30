"""Colleague PPO design using the existing biped RSL-RL 3.1.2 API."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg
from .mdp.symmetry import compute_symmetric_states


@configclass
class W1196V2PPORunnerCfg(BasePPORunnerCfg):
    seed = 42
    device = "cuda:0"
    experiment_name = "w1196_v2_colleague_implicit"
    run_name = "v2_seed42"
    logger = "tensorboard"
    resume = False
    clip_actions = 5.0

    def __post_init__(self):
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=1.0,
            data_augmentation_func=compute_symmetric_states,
        )
