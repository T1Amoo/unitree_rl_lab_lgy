"""Pure tensor helpers for terrain-conditioned V2 constraints (SI units)."""
import math
import torch


def flat_weight(normal, valid):
    # Magnitude, not command-direction grade: sideways on a bank is still sloped.
    angle = torch.atan2(normal[..., :2].norm(dim=-1), normal[..., 2])
    u = ((angle-math.radians(2))/math.radians(4)).clamp(0, 1)
    w = 1-u.square()*(3-2*u)
    return torch.where(valid, w, torch.ones_like(w))


def clearance_loss(height, phase, stance_ratio=.6, target=.04):
    progress = ((phase-stance_ratio)/(1-stance_ratio)).clamp(0, 1)
    swing_weight = torch.sin(math.pi*progress).square() * (phase>stance_ratio)
    return (swing_weight*((target-height).clamp_min(0)/target).square().clamp_max(4)).mean(-1)


REVISION_DETAIL = '20261113_flat_posture_slip'


class CycleProgress:
    """Rolling complete gait window. Commands/resets invalidate only affected rows."""
    def __init__(self, n, window, device):
        self.window = window
        self.errors = torch.zeros((window, n), device=device)
        self.speeds = torch.zeros_like(self.errors)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.previous_command = torch.zeros((n, 3), device=device)
        self.score = torch.zeros(n, device=device)
        self.progress = torch.zeros_like(self.score)
        self.cursor = 0

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        self.errors[:, ids] = 0
        self.speeds[:, ids] = 0
        self.count[ids] = 0
        self.previous_command[ids] = 0
        self.score[ids] = 0
        self.progress[ids] = 0

    def update(self, command, velocity):
        speed = command[:, :2].norm(dim=-1)
        active = speed > .08
        changed = ((command[:, :2]-self.previous_command[:, :2]).norm(dim=-1) > .05)
        changed |= (command[:, 2]-self.previous_command[:, 2]).abs() > .1
        self.reset(changed | ~active)
        along = (velocity[:, :2]*command[:, :2]).sum(-1)/speed.clamp_min(.08)
        self.errors[self.cursor] = torch.where(active, along-speed, 0.)
        self.speeds[self.cursor] = torch.where(active, speed, 0.)
        self.count = torch.where(active, (self.count+1).clamp_max(self.window), 0)
        valid = self.count == self.window
        error = self.errors.mean(0)
        requested = self.speeds.mean(0)
        self.score = torch.exp(-(error/.2).square()) * valid
        self.progress = ((error+requested)/requested.clamp_min(.08)).clamp(0, 1)*valid
        self.previous_command.copy_(command)
        self.cursor = (self.cursor+1) % self.window
        return self.score


def pitch_excess(gravity, limit_deg=5., scale_deg=5.):
    """Dead zone permits normal gait pitch; penalize sustained larger flat lean."""
    pitch=torch.asin(gravity[...,0].clamp(-1,1)).abs()
    return ((pitch-math.radians(limit_deg)).clamp_min(0)/math.radians(scale_deg)).square()
