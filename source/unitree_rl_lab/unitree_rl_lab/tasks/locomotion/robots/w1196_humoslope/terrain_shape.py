"""Pure NumPy shape for deterministic terrain tests without Isaac startup."""
import math
import numpy as np


def track_heights(x, y, grade, *, sign=1., bank=0., roughness=0.,
                  flat_half_width=1.25,ramp_length=1.5,plateau_length=.5):
    radius = np.abs(x)
    end=flat_half_width+2*ramp_length+plateau_length
    ridge = np.minimum(np.clip(radius-flat_half_width,0,ramp_length),np.clip(end-radius,0,ramp_length))
    envelope = np.clip((radius-flat_half_width)/.5,0,1)*np.clip((end+.5-radius)/.5,0,1)
    return sign*math.tan(grade)*ridge + envelope*(math.tan(bank)*y+roughness*np.sin(5*x)*np.sin(7*y))
