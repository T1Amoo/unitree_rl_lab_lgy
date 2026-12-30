from isaaclab.utils import configclass
from ..w1196_v8.agents import W1196V8PPORunnerCfg


@configclass
class HumoSlopePPORunnerCfg(W1196V8PPORunnerCfg):
    experiment_name = 'w1196_humoslope'
    run_name = 'two_stage_pace'
    max_iterations = 10000

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg.data_augmentation_func = (
            'unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.symmetry:compute_symmetric_states')
