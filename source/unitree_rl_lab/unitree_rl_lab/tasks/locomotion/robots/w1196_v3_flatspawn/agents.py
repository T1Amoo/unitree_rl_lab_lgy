from isaaclab.utils import configclass
from ..w1196_v2.agents import W1196V2PPORunnerCfg


@configclass
class W1196V3FlatSpawnPPORunnerCfg(W1196V2PPORunnerCfg):
    experiment_name = "w1196_v3_flatspawn_implicit"
    run_name = "v3_flatspawn_scratch_seed42"
    resume = False
    load_run = ""
    load_checkpoint = ""

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.3
        self.algorithm.entropy_coef = 0.002
        self.algorithm.learning_rate = 3e-4
