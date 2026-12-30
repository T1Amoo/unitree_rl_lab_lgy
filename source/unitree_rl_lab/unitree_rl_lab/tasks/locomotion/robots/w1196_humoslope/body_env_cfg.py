"""W1196 adaptation of HumoSlope; constants are engineering defaults, not G1 claims."""
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainGeneratorCfg, MeshPlaneTerrainCfg
from ..w1196_v8.body_env_cfg import W1196V8EnvCfg
from .terrain import CompoundTrackCfg
from . import mdp


def terrain_config(stage):
    terrains = {
        'flat': MeshPlaneTerrainCfg(proportion=.4 if stage == 1 else .3),
        'ridge': CompoundTrackCfg(proportion=.3 if stage == 1 else .25),
        'trough': CompoundTrackCfg(proportion=.3 if stage == 1 else .25, profile_sign=-1.),
    }
    if stage == 2:
        terrains.update(
            bank_left=CompoundTrackCfg(proportion=.1, bank_deg=3., roughness=.004),
            bank_right=CompoundTrackCfg(proportion=.1, bank_deg=-3., roughness=.004))
        for name, terrain in terrains.items():
            if name != 'flat': terrain.randomize_segments = True
    return TerrainGeneratorCfg(size=(12., 6.), border_width=10., num_rows=10, num_cols=10,
        horizontal_scale=.1, vertical_scale=.005, use_cache=False,
        curriculum=True, difficulty_range=(0., 1.), sub_terrains=terrains)


@configclass
class HumoSlopeStage1Cfg(W1196V8EnvCfg):
    humoslope_stage: int = 1
    # Nominal default-pose full-body CoM above capsule sole plane, from W1196 FK.
    humoslope_nominal_com_height: float = .3856
    humoslope_swing_beta0: float | None = None
    humoslope_swing_beta1: float | None = None

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = terrain_config(self.humoslope_stage)
        self.scene.terrain.max_init_terrain_level = 1
        # Reset wholly inside a flat patch; retain V8 yaw distribution and commands.
        self.events.reset_base.params['pose_range']['x'] = (-.2, .2)
        self.events.reset_base.params['pose_range']['y'] = (-.2, .2)
        # A 15-degree ramp needs mu > tan(15deg) even quasi-statically. Keep
        # a useful margin; a low-friction stress test is a separate eval cell.
        for key in ('static_friction_range', 'dynamic_friction_range'):
            self.events.physics_material.params[key] = (.4, 1.3)
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_curriculum)
        self.terminations.tile_exit = DoneTerm(func=mdp.tile_exit, time_out=True)
        self.observations.critic.height_scan = ObsTerm(func=mdp.height_scan49, clip=(-1., 1.))
        self.rewards.slope_zmp = RewTerm(func=mdp.zmp_reward, weight=.3)
        # Slope adaptation must not be penalized as vertical travel or nonhorizontal soles.
        self.rewards.base_linear_velocity.func = mdp.normal_velocity_l2
        self.rewards.feet_flat = RewTerm(func=mdp.slope_feet_alignment, weight=-.3)
        self.rewards.flat_orientation.weight = -.3


@configclass
class HumoSlopeStage2Cfg(HumoSlopeStage1Cfg):
    humoslope_stage: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.rewards.slope_zmp = None
        self.rewards.base_height = None
        self.observations.critic.pca5 = ObsTerm(func=mdp.pca5)
        self.rewards.bsga_com = RewTerm(func=mdp.com_reward, weight=.5)
        self.rewards.bsga_bio = RewTerm(func=mdp.biomechanics_reward, weight=.10)
        self.rewards.bsga_swing = RewTerm(func=mdp.swing_reward, weight=.15)
