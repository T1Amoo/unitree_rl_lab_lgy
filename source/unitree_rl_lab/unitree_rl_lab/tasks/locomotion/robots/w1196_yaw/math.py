"""Heading geometry and cycle history, independent of simulator imports."""
import math
import torch


def wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def heading_and_rate(quat_wxyz, omega_world):
    w, x, y, z = quat_wxyz.unbind(-1)
    forward = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), -1)
    derivative = torch.linalg.cross(omega_world, forward)
    horizontal_sq = forward[:, :2].square().sum(-1)
    # Heading is undefined when the forward axis is nearly vertical.
    valid = horizontal_sq > .04
    rate = (forward[:, 0]*derivative[:, 1]-forward[:, 1]*derivative[:, 0])/horizontal_sq.clamp_min(.04)
    return torch.atan2(forward[:, 1], forward[:, 0]), rate, valid


class HeadingHistory:
    """Integrate commanded yaw over exactly N measured heading increments.

    Called at reward time: IsaacLab computes commands AFTER reward/reset, so the
    current command belongs to the just-completed physics interval. Resets prime
    the first observation without an increment.
    """
    def __init__(self, count, steps, dt, device):
        self.steps, self.dt, self.index = steps, dt, 0
        self.increments = torch.zeros(steps, count, device=device)
        self.commands = torch.zeros(steps, count, 3, device=device)
        self.good = torch.zeros(steps, count, dtype=torch.bool, device=device)
        self.previous_heading = torch.zeros(count, device=device)
        self.primed = torch.zeros(count, dtype=torch.bool, device=device)

    def reset(self, ids):
        self.good[:, ids] = False
        self.primed[ids] = False

    def push(self, heading, command, valid, lengths=None):
        delta = wrap(heading-self.previous_heading)
        self.increments[self.index] = delta-command[:, 2]*self.dt
        self.commands[self.index] = command
        self.good[self.index] = self.primed & valid
        self.index = (self.index+1) % self.steps
        self.previous_heading.copy_(heading)
        self.primed.copy_(valid)
        if lengths is not None:
            age = (self.index - 1 - torch.arange(self.steps, device=heading.device)) % self.steps
            used = age[:,None] < lengths
            low = self.commands.masked_fill(~used[:,:,None], torch.inf).amin(0)
            high = self.commands.masked_fill(~used[:,:,None], -torch.inf).amax(0)
            settled = ((high-low) <= command.new_tensor([.05,.05,.1])).all(-1)
            return (self.increments * used).sum(0), (self.good | ~used).all(0) & settled
        low = torch.minimum(self.commands.amin(0), command)
        high = torch.maximum(self.commands.amax(0), command)
        settled = ((high-low) <= command.new_tensor([.05, .05, .1])).all(-1)
        complete = self.good.all(0) & settled
        # Do not wrap the integrated residual: a full unwanted revolution must
        # never alias to zero error.
        return self.increments.sum(0), complete


def net_yaw_cost(error, valid, cycles=2):
    return (error/math.radians(cycles)).square().clamp(max=4.)*valid


def sample_friction(nominal, env_ids, scale_range=(.8, 1.2), generator=None):
    """nominal is [env, joint, static/dynamic/viscous], never modified.

    Static and dynamic use the same multiplier; viscous uses a separate draw.
    All joints/environments, including L/R counterparts, sample independently.
    """
    low, high = scale_range
    if not 0 < low <= 1 <= high:
        raise ValueError('Friction scaling must be positive and contain nominal 1')
    base = nominal[env_ids]
    if not torch.isfinite(base).all() or (base < 0).any() or (base[..., 1] > base[..., 0]).any():
        raise ValueError('Invalid nominal friction; require 0 <= dynamic <= static')
    factors = torch.rand((*base.shape[:2], 2), device=base.device, generator=generator)*(high-low)+low
    multipliers = torch.stack((factors[..., 0], factors[..., 0], factors[..., 1]), -1)
    return base*multipliers, multipliers
