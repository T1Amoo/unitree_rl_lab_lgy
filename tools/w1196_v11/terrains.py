"""Standard rough mesh with an explicit post-interpolation 2 cm height bound."""
import numpy as np
from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
from isaaclab.terrains.height_field.utils import height_field_to_mesh

@height_field_to_mesh
def bounded_random_uniform_terrain(difficulty, cfg):
    # Cubic interpolation in the official generator can overshoot its inputs.
    heights = random_uniform_terrain.__wrapped__(difficulty, cfg)
    return np.clip(heights, round(-.01/cfg.vertical_scale), round(.01/cfg.vertical_scale)).astype(np.int16)
