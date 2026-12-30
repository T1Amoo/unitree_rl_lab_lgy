"""Seed official actuator delay buffers with the newly reset pose."""
import torch
from isaaclab.envs import ManagerBasedRLEnv


class W1196V5Env(ManagerBasedRLEnv):
    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        robot=self.scene['robot']
        q=robot.data.joint_pos[env_ids].clone()
        robot.set_joint_position_target(q,env_ids=env_ids)
        robot.set_joint_velocity_target(torch.zeros_like(q),env_ids=env_ids)
        robot.set_joint_effort_target(torch.zeros_like(q),env_ids=env_ids)
