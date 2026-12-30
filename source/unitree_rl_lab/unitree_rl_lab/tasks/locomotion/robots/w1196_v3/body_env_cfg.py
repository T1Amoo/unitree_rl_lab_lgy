"""V3 uses the validated stop-task configuration from the first training update."""

from isaaclab.utils import configclass
from ..w1196_v2_stop.body_env_cfg import W1196V2StopEnvCfg


@configclass
class W1196V3EnvCfg(W1196V2StopEnvCfg):
    """Same standing objectives and original implicit actuators; a fresh policy."""


@configclass
class W1196V3PlayEnvCfg(W1196V3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 5
