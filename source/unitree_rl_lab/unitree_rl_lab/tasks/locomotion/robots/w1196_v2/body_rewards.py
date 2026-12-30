from __future__ import annotations
import torch
from typing import TYPE_CHECKING
from isaaclab.managers import SceneEntityCfg
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def base_yaw_no_command_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize body-z angular speed squared when abs(yaw command) < 0.1 rad/s.

    Angular speed is in rad/s. Translation commands do not disable this cost;
    yaw commands at or above the magnitude threshold do. This does not constrain absolute heading.
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("base_velocity")
    return asset.data.root_ang_vel_b[:, 2].square() * (command[:, 2].abs() < 0.1)

def feet_contact_yaw_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    min_force: float = 5.0,
    full_force: float = 20.0,
) -> torch.Tensor:
    """Penalize foot spin about the resultant contact normal, gated by vertical load.

    Forces are in N and angular velocities in rad/s. Asset and sensor selectors
    must resolve to the same foot order. Unloaded swing feet are unconstrained.
    Isaac's net_forces_w contains normal forces only, excluding friction forces.
    """
    if not 0.0 <= min_force < full_force:
        raise ValueError("feet contact yaw requires 0 <= min_force < full_force")
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    normal_force = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    vertical_force = normal_force[..., 2]
    contact_weight = ((vertical_force - min_force) / (full_force - min_force)).clamp(0.0, 1.0)
    # shortcut: non-coplanar contacts use a resultant normal; resolve per-contact normals if needed.
    normal = normal_force / torch.linalg.vector_norm(normal_force, dim=-1, keepdim=True).clamp_min(1e-6)
    yaw_rate = (asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :] * normal).sum(dim=-1)
    return (contact_weight * yaw_rate.square()).sum(dim=1)
