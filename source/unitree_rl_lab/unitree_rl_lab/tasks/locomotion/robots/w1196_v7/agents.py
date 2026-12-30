from isaaclab.utils import configclass
from ..w1196_v6.agents import W1196V6PPORunnerCfg, configure_symmetry


@configclass
class W1196V7PPORunnerCfg(W1196V6PPORunnerCfg):
    experiment_name = 'w1196_v7_pace_dc'
    run_name = 'v7_colleague_groups_symmetry_off_seed42'
    max_iterations = 100000

    def __post_init__(self):
        super().__post_init__()
        configure_symmetry(self, 'off')
