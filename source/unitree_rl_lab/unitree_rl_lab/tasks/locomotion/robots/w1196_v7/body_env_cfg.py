"""V7 keeps V6 PACE dynamics and objectives, with colleague contact/delay groups."""
from isaaclab.utils import configclass
from ..w1196_v6.body_env_cfg import W1196V6EnvCfg, configure_randomization


@configclass
class W1196V7EnvCfg(W1196V6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_randomization(self, 'colleague')
