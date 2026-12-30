"""Colleague's paired encoder observation/target calibration randomization.

q_encoder = q_physical + bias. PACE's internal encoder_bias stays zero: this
calibration error is represented once at the policy I/O boundary.
"""
import math
import torch
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.managers import SceneEntityCfg


def randomize_joint_zero_bias(env, env_ids, bias_range, asset_cfg=SceneEntityCfg('robot'),
                              other_joint_bias_deg=None):
    asset = env.scene[asset_cfg.name]
    count = asset.data.joint_pos.shape[1]
    if not hasattr(env, '_joint_zero_bias'):
        env._joint_zero_bias = torch.zeros(env.num_envs, count, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    joint_ids = torch.arange(count, device=env.device)[asset_cfg.joint_ids]
    env._joint_zero_bias[env_ids] = 0.
    env._joint_zero_bias[env_ids[:, None], joint_ids[None, :]] = torch.empty(
        len(env_ids), len(joint_ids), device=env.device
    ).uniform_(*bias_range)
    if other_joint_bias_deg is not None:
        # The original selector resolves L5/R5 by name. Draw once for the
        # complementary joints in the articulation's own order at this reset.
        mask = torch.ones(count, dtype=torch.bool, device=env.device)
        mask[joint_ids] = False
        other_ids = torch.arange(count, device=env.device)[mask]
        limit = math.radians(other_joint_bias_deg)
        env._joint_zero_bias[env_ids[:, None], other_ids[None, :]] = torch.empty(
            len(env_ids), len(other_ids), device=env.device
        ).uniform_(-limit, limit)


def joint_pos_rel_biased(env, asset_cfg=SceneEntityCfg('robot')):
    asset = env.scene[asset_cfg.name]
    relative = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    bias = getattr(env, '_joint_zero_bias', None)
    return relative if bias is None else relative + bias[:, asset_cfg.joint_ids]


class ZeroBiasJointPositionAction(JointPositionAction):
    def apply_actions(self):
        target = self.processed_actions
        bias = getattr(self._env, '_joint_zero_bias', None)
        if bias is not None:
            target = target - bias[:, self._joint_ids]
        # Preserve the encoder-coordinate limits and avoid subtracting again on
        # each physics substep. This matches the colleague's action implementation.
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
