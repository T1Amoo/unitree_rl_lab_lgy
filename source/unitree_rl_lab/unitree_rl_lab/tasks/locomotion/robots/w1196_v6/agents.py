from isaaclab.utils import configclass
from ..w1196_v5.agents import W1196V5PPORunnerCfg


@configclass
class W1196V6PPORunnerCfg(W1196V5PPORunnerCfg):
    experiment_name='w1196_v6_pace_dc'
    run_name='v6_highspeed_refit_delay_bias_seed42'


def configure_symmetry(agent, mode):
    """A PPO option, not an environment reward; disable both mechanisms together."""
    if mode == 'off':
        agent.algorithm.symmetry_cfg = None
    elif mode == 'full':
        agent.algorithm.symmetry_cfg = W1196V5PPORunnerCfg().algorithm.symmetry_cfg
    else:
        raise ValueError(f'Unknown symmetry mode: {mode}')
