"""Reward returning to the W1196 standing width after an external disturbance."""
import torch

from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_FEET_WIDTH
from ..w1196_v14.disturbances import relaxation


def recovered_stance_width(env, asset_cfg, sensor_cfg, target_width_m=W1196_FEET_WIDTH,
                           width_scale_m=.035, settled_speed_mps=.10):
    """Credit a quiet, weight-bearing stance relative to the current body heading."""
    released_at = env._v15_disturbance_release_tick
    released = (released_at >= 0) & (env.common_step_counter >= released_at)
    ready = released * (1. - relaxation(env))

    data = env.scene[asset_cfg.name].data
    ankles = data.body_link_pos_w[:, asset_cfg.body_ids, :2]  # Link_R6, Link_L6
    span = ankles[:, 1] - ankles[:, 0]
    yaw = data.heading_w
    width = span[:, 1] * yaw.cos() - span[:, 0] * yaw.sin()
    width_score = 1. / (1. + ((width - target_width_m) / width_scale_m).square())

    speed = data.root_com_lin_vel_w[:, :2].norm(dim=1)
    speed_gate = (2. - speed / settled_speed_mps).clamp(0., 1.)
    load = env.scene[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    # The weaker foot must carry a meaningful share of the current vertical load.
    min_load = load.min(dim=1).values
    supported = (min_load > 5.) & (min_load > .15 * load.sum(dim=1))
    return ready * speed_gate * supported * width_score
