from isaaclab.utils import configclass
from ..w1196_v2.agents import W1196V2PPORunnerCfg


@configclass
class W1196V5PPORunnerCfg(W1196V2PPORunnerCfg):
    experiment_name='w1196_v5_pace_dc'
    run_name='v5_official_pace_dc_seed42'
