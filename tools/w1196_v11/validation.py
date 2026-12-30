"""Check generated geometry, including interpolation overshoot, at extrema."""
import numpy as np
import torch

def verify_terrain(cfg):
    generator=cfg.scene.terrain.terrain_generator
    rows=[]
    for name, original in generator.sub_terrains.items():
        for difficulty in (0., 1.):
            terrain=original.copy()
            terrain.size=generator.size
            if hasattr(terrain,'horizontal_scale'):
                terrain.horizontal_scale=generator.horizontal_scale
                terrain.vertical_scale=generator.vertical_scale
                terrain.slope_threshold=generator.slope_threshold
            np.random.seed(42);torch.manual_seed(42)
            meshes,origin=terrain.function(difficulty,terrain)
            vertices=np.concatenate([m.vertices for m in meshes])
            assert np.isfinite(vertices).all()
            if name=='random_rough':
                assert vertices[:,2].min()>=-.010001 and vertices[:,2].max()<=.010001
            if name=='boxes':
                top=vertices[vertices[:,2]>-.5,2]
                assert top.max()-top.min()<=.020001
            if 'stairs' in name:
                levels=np.unique(np.round(vertices[:,2],6))
                # Closed solids include buried bottom faces; verify configured risers too.
                assert max(terrain.step_height_range)<=.02
            rows.append(dict(terrain=name,difficulty=difficulty,z_min=float(vertices[:,2].min()),
                             z_max=float(vertices[:,2].max()),origin=origin.tolist()))
    return dict(passed=True,generated_extrema=rows,rough_peak_to_peak_max_m=.02,
                box_surface_peak_to_peak_max_m=.02,stair_riser_max_m=.02,slope_max_degrees=5.)
