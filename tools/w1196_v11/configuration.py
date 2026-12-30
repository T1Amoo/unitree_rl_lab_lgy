"""Small W1196 rough-terrain continuation, preserving V8 control objectives."""
import hashlib
import math
from .terrains import bounded_random_uniform_terrain
import inspect
from pathlib import Path
from isaaclab.terrains.config import rough
from isaaclab.managers import CurriculumTermCfg, TerminationTermCfg, SceneEntityCfg
from . import rewards
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.curriculums import terrain_levels_vel


def configure(cfg, forward_max=.5, source_checkpoint=None):
    if forward_max not in (.3, .5):
        raise ValueError('V11 forward cap must be 0.3 or 0.5 m/s')
    before=cfg.copy()
    terrain=rough.ROUGH_TERRAINS_CFG.copy()
    terrain.seed=cfg.seed
    terrain.curriculum=True
    terrain.vertical_scale=.0025
    for key in ('pyramid_stairs','pyramid_stairs_inv'):
        terrain.sub_terrains[key].step_height_range=(.005,.02)
    terrain.sub_terrains['boxes'].grid_height_range=(.0025,.01)
    terrain.sub_terrains['random_rough'].noise_range=(-.01,.01)
    terrain.sub_terrains['random_rough'].noise_step=.0025
    terrain.sub_terrains['random_rough'].function=bounded_random_uniform_terrain
    for key in ('hf_pyramid_slope','hf_pyramid_slope_inv'):
        terrain.sub_terrains[key].slope_range=(0.,math.tan(math.radians(5.)))
    cfg.scene.terrain.terrain_generator=terrain
    cfg.scene.terrain.max_init_terrain_level=0
    cfg.curriculum.terrain_levels=CurriculumTermCfg(func=terrain_levels_vel)
    cfg.rewards.base_height.func=rewards.base_height_l2
    cfg.terminations.no_ground_hits=TerminationTermCfg(func=rewards.no_ground_hits,params={'sensor_cfg':SceneEntityCfg('height_scanner')})
    assert tuple(cfg.commands.base_velocity.ranges.lin_vel_x)==(-.3,.5)
    cfg.commands.base_velocity.ranges.lin_vel_x=(-.3,forward_max)
    cfg.commands.base_velocity.limit_ranges.lin_vel_x=(-.3,forward_max)
    assert cfg.gait.period==.6
    normalized=cfg.copy()
    normalized.scene.terrain=before.scene.terrain
    normalized.curriculum=before.curriculum
    normalized.rewards=before.rewards
    normalized.terminations=before.terminations
    normalized.commands.base_velocity.ranges.lin_vel_x=before.commands.base_velocity.ranges.lin_vel_x
    normalized.commands.base_velocity.limit_ranges.lin_vel_x=before.commands.base_velocity.limit_ranges.lin_vel_x
    assert normalized.to_dict()==before.to_dict(),'Unexpected V11 configuration change'
    source=Path(inspect.getfile(rough))
    return dict(version='v11',source_checkpoint=('V8 flat '+str(source_checkpoint)) if source_checkpoint else 'supplied V8 flat checkpoint',
        terrain_source=str(source),terrain_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        unchanged=['reward weights and finite-hit height formula','actuators','observations','actions','lateral and yaw commands','randomization','gait','PPO'],
        height_scan_fix='mean over finite hits; terminate episode if no hits; preserve reward weight',
        command_x=[-.3,forward_max],command_limit_x=[-.3,forward_max],gait_period=.6,initial_terrain_level=0,
        terrain_curriculum='IsaacLab terrain_levels_vel',tile_size=list(terrain.size),
        proportions={k:v.proportion for k,v in terrain.sub_terrains.items()},
        stair_height_m=[.005,.02],box_half_amplitude_m=[.0025,.01],box_max_peak_to_peak_m=.02,
        rough_height_bounds_m=[-.01,.01],rough_max_peak_to_peak_m=.02,
        rough_height_step_m=.0025,slope_max_degrees=5.,slope_tangent=[0.,math.tan(math.radians(5.))],vertical_scale_m=.0025)
