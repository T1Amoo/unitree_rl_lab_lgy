from isaaclab.utils import configclass
from ..w1196_v2.agents import W1196V2PPORunnerCfg


@configclass
class W1196V4PPORunnerCfg(W1196V2PPORunnerCfg):
    experiment_name='w1196_v4_pace'
    run_name='v4_pace_only_seed42'
