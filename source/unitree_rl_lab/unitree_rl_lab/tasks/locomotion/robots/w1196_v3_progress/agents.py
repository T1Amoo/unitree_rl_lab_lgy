from isaaclab.utils import configclass
from ..w1196_v3_flatspawn.agents import W1196V3FlatSpawnPPORunnerCfg
from .symmetry import compute_symmetric_states


@configclass
class W1196V3ProgressPPORunnerCfg(W1196V3FlatSpawnPPORunnerCfg):
    run_name='v3_progress_scratch_seed42'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg.data_augmentation_func=compute_symmetric_states
