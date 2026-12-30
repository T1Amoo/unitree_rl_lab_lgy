"""Frame/name conversion only; no encoder zero offsets or actuator modifications."""
import numpy as np
from .motion_reference import rotation_matrix


def quaternion_product(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


def imu_to_body(quaternion, angular_velocity, mount):
    mount = np.asarray(mount, dtype=float)
    rotation = rotation_matrix(mount)
    quaternion = np.asarray(quaternion, dtype=float)
    rotation_matrix(quaternion)  # Validate before normalization.
    quaternion = quaternion / np.linalg.norm(quaternion)
    mount = mount / np.linalg.norm(mount)
    inverse = mount * [1., -1., -1., -1.]
    omega = np.asarray(angular_velocity, dtype=float)
    if omega.shape != (3,) or not np.isfinite(omega).all():
        raise ValueError('Invalid IMU angular velocity')
    return quaternion_product(quaternion, inverse).astype(np.float32), (rotation @ omega).astype(np.float32)


def joint_order(names, expected):
    names = [name.removeprefix('joint_') for name in names]
    if len(names) != len(set(names)) or not set(expected).issubset(names):
        raise ValueError('JointState.name must uniquely identify all 12 W1196 joints')
    return [names.index(name) for name in expected]
