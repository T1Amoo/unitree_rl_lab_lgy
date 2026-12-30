from isaaclab.utils import configclass
from ..w1196_v7.agents import W1196V7PPORunnerCfg
from ..w1196_v6.agents import configure_symmetry


@configclass
class W1196V8PPORunnerCfg(W1196V7PPORunnerCfg):
    experiment_name = 'w1196_v8_pace_dc'
    run_name = 'v8_dyno_refit_symmetry_seed42'
    max_iterations = 100000

    def __post_init__(self):
        super().__post_init__()
        configure_symmetry(self, 'full')
