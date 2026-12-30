"""Explicit PD and four-quadrant clipping matching IsaacLab DCMotor / PACE 0.2.0."""
import numpy as np


def dc_effort(target, position, velocity, kp, kd, effort_limit, velocity_limit, saturation_effort):
    computed=kp*(target-position)-kd*velocity
    corner=velocity_limit*(1+effort_limit/saturation_effort)
    clipped_velocity=np.clip(velocity,-corner,corner)
    upper=np.minimum(effort_limit,saturation_effort*(1-clipped_velocity/velocity_limit))
    lower=np.maximum(-effort_limit,saturation_effort*(-1-clipped_velocity/velocity_limit))
    return computed,np.clip(computed,lower,upper)
