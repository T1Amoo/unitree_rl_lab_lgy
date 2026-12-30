"""Continuous bidirectional ridge: flat start, up ramp, crest, down ramp, flat finish."""
import numpy as np
import trimesh
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass


def ridge_height(x, slope):
    """Coordinates relative to spawn; central flat half-width 1 m."""
    x = np.abs(np.asarray(x))
    return slope * np.minimum(np.clip(x - 1.0, 0.0, 1.25), np.clip(4.0 - x, 0.0, 1.25))


def flat_start_ridge(difficulty, cfg):
    # Generator difficulty in row zero is [0,.1): exactly flat, not a tiny slope.
    level = min(9, int(difficulty * 10))
    slope = cfg.max_slope * level / 9.0
    x = np.array([-cfg.size[0]/2, -4., -2.75, -2.25, -1., 0., 1., 2.25, 2.75, 4., cfg.size[0]/2])
    z = ridge_height(x, slope)
    vertices = np.array([[xx + cfg.size[0]/2, yy, zz] for xx, zz in zip(x, z) for yy in (0., cfg.size[1])])
    faces = []
    for i in range(len(x)-1):
        j = 2*i
        faces += [[j, j+2, j+1], [j+1, j+2, j+3]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return [mesh], np.array([cfg.size[0]/2, cfg.size[1]/2, 0.])


@configclass
class FlatStartRidgeCfg(SubTerrainBaseCfg):
    function = flat_start_ridge
    max_slope: float = 0.25
