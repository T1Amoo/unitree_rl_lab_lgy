"""Independent V3 experiment with no checkpoint or optimizer restoration."""

from isaaclab.utils import configclass
from ..w1196_v2.agents import W1196V2PPORunnerCfg


@configclass
class W1196V3PPORunnerCfg(W1196V2PPORunnerCfg):
    experiment_name = "w1196_v3_stand_walk_implicit"
    run_name = "v3_scratch_seed42"
    resume = False
    load_run = ""
    load_checkpoint = ""
