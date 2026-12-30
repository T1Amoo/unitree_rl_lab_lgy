"""Keep recorded data intact while applying the reviewed simulation support pose."""
import numpy as np
from protocol import support_override_index


def replay_inputs(data):
    target=np.asarray(data['des_dof_pos']).copy()
    initial=np.asarray(data['dof_pos'])[0].copy()
    velocity=np.asarray(data['dof_vel'])[0].copy()
    override=data.get('support_pose_override')
    if override:
        index=support_override_index(data['active_joint'],override,data['joint_names'],data['contract']['default_joint_pos'])
        if np.max(np.abs(target[:,index]-override['real_target_rad']))>1e-5:
            raise ValueError('Unsupported support pose replay mapping')
        target[:,index]=override['simulation_target_rad']
        initial[index]=override['simulation_target_rad'];velocity[index]=0.
    return target,initial,velocity
