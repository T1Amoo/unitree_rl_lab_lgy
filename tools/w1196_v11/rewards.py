"""Preserve the height objective while handling ray-caster no-hit sentinels."""
import torch
from isaaclab.managers import SceneEntityCfg


def finite_ground_height(hits, fallback):
    valid=torch.isfinite(hits)
    count=valid.sum(-1)
    ground=torch.where(valid,hits,torch.zeros_like(hits)).sum(-1)/count.clamp_min(1)
    return torch.where(count>0,ground,fallback), count==0


def base_height_l2(env, target_height, sensor_cfg, asset_cfg=SceneEntityCfg('robot')):
    heights=env.scene[sensor_cfg.name].data.ray_hits_w[...,2]
    ground,_=finite_ground_height(heights,env.scene.env_origins[:,2])
    return (env.scene[asset_cfg.name].data.root_pos_w[:,2]-target_height-ground).square()


def no_ground_hits(env, sensor_cfg):
    return ~torch.isfinite(env.scene[sensor_cfg.name].data.ray_hits_w[...,2]).any(-1)
