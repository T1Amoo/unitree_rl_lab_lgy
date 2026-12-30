"""Continuous flat-spawn compound ramps for a small 12-DoF biped."""
import math
import numpy as np
import trimesh
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass
from .terrain_shape import track_heights


def compound_track(difficulty, cfg):
    # Row zero is precisely flat. Reach the configured cap in the last row.
    level = min(9, max(0, int(difficulty*10))) / 9.
    x = np.linspace(-cfg.size[0]/2, cfg.size[0]/2, round(cfg.size[0]/.05)+1)
    y = np.linspace(-cfg.size[1]/2, cfg.size[1]/2, round(cfg.size[1]/.1)+1)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    ramp = np.random.uniform(1.,1.5) if cfg.randomize_segments else cfg.ramp_length
    plateau = np.random.uniform(.3,.7) if cfg.randomize_segments else cfg.plateau_length
    zz = track_heights(xx, yy, math.radians(cfg.max_grade_deg)*level,
                       sign=cfg.profile_sign, bank=math.radians(cfg.bank_deg)*level,
                       roughness=cfg.roughness*level,ramp_length=ramp,plateau_length=plateau)
    vertices = np.column_stack((xx.ravel()+cfg.size[0]/2,
                                yy.ravel()+cfg.size[1]/2, zz.ravel()))
    ny = len(y)
    i, j = np.meshgrid(np.arange(len(x)-1), np.arange(ny-1), indexing='ij')
    q = (i*ny+j).ravel()
    faces = np.concatenate((np.column_stack((q,q+ny,q+1)),
                            np.column_stack((q+1,q+ny,q+ny+1))))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    return [mesh], np.array([cfg.size[0]/2, cfg.size[1]/2, 0.])


@configclass
class CompoundTrackCfg(SubTerrainBaseCfg):
    function = compound_track
    max_grade_deg: float = 15.
    profile_sign: float = 1.
    bank_deg: float = 0.
    roughness: float = 0.
    randomize_segments: bool = False
    ramp_length: float = 1.5
    plateau_length: float = .5
