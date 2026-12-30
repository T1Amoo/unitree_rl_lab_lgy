"""Simulator-independent HumoSlope kernels; SI units, heading-frame terrain points.

Equations: arXiv:2607.07830v1, sections 3.1--3.2. W1196-specific motion
gating and numerical validity rules are engineering extensions, not paper settings.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class TerrainPlane:
    normal: torch.Tensor
    center: torch.Tensor
    slope: torch.Tensor
    bank: torch.Tensor
    valid: torch.Tensor

    def descriptor(self, threshold=math.radians(2)):
        # Paper Eq. 1, NOT [nx, ny, nz, slope, bank].
        return torch.stack((self.slope, self.bank, self.slope.abs(),
                            (self.slope > threshold).float(),
                            (self.slope < -threshold).float()), dim=-1)


def fit_plane(points, valid=None):
    """Batch PCA on actual hit coordinates [N,K,3]; invalid scans become flat."""
    mask = torch.isfinite(points).all(-1)
    if valid is not None:
        mask &= valid
    safe = torch.where(mask[..., None], points, torch.zeros_like(points))
    count = mask.sum(-1).clamp_min(1)
    center = safe.sum(1) / count[:, None]
    delta = (safe - center[:, None]) * mask[..., None]
    cov = delta.transpose(1, 2) @ delta / count[:, None, None]
    eig, vectors = torch.linalg.eigh(cov)
    normal = vectors[..., 0]
    normal = torch.where(normal[:, 2:3] < 0, -normal, normal)
    good = (mask.sum(-1) >= 3) & (eig[:, 1] > 1e-8) & (normal[:, 2] > .2)
    flat = torch.zeros_like(normal); flat[:, 2] = 1
    normal = torch.where(good[:, None], normal, flat)
    return TerrainPlane(normal, center, torch.atan2(-normal[:, 0], normal[:, 2]),
                        torch.atan2(-normal[:, 1], normal[:, 2]), good)


def compress_scan(heights):
    """Isaac GridPattern xy ordering: flattened [y=11,x=17] -> [y=7,x=7]."""
    if heights.shape[-1] != 187:
        raise ValueError('Expected 11 x 17 heading-aligned rays')
    heights = torch.nan_to_num(heights, nan=1., posinf=1., neginf=-1.).clamp(-1, 1)
    return F.interpolate(heights.reshape(-1, 1, 11, 17), (7, 7),
                         mode='bilinear', align_corners=True).flatten(1)


def motion_grade(normal, command, threshold=.08):
    """Signed terrain grade ALONG requested translation, including reverse/sideways."""
    speed = command[:, :2].norm(dim=-1)
    direction = command[:, :2] / speed.clamp_min(1e-6)[:, None]
    grade = torch.atan2(-(normal[:, :2] * direction).sum(-1), normal[:, 2])
    active = speed > threshold
    return torch.where(active, grade, torch.zeros_like(grade)), active


def slope_zmp(com, acceleration, feet, normals, forces, *, sigma=.04, min_force=5.):
    """Apparent-force intersection with DOMINANT stance foot plane (Sec. 3.1).

    The support anchor is force-weighted; the normal is not averaged. This is a
    point-mass regularizer, not full centroidal ZMP or a support-polygon certificate.
    """
    magnitude = forces.norm(dim=-1)
    weight = magnitude + 1e-6
    anchor = (feet * weight[..., None]).sum(1) / weight.sum(1)[:, None]
    row = torch.arange(len(com), device=com.device)
    normal = normals[row, magnitude.argmax(-1)]
    normal = F.normalize(normal, dim=-1)
    gravity = torch.zeros_like(com); gravity[:, 2] = -9.81
    apparent = gravity - acceleration
    denominator = (apparent * normal).sum(-1)
    safe = torch.where(denominator.abs() > 1e-4, denominator, torch.ones_like(denominator))
    t = ((anchor - com) * normal).sum(-1) / safe
    point = com + t[:, None] * apparent
    distance = (point - anchor).norm(dim=-1)
    valid = ((magnitude.sum(-1) >= min_force) & (denominator < -1e-4)
             & (normal[:, 2] > .2) & (t >= 0) & torch.isfinite(distance))
    reward = torch.where(valid, torch.exp(-distance / sigma), torch.zeros_like(distance))
    return reward, distance, valid, anchor


def com_target(grade, nominal=.3856, up_offset=.025, down_offset=.02,
               max_grade=math.radians(15)):
    intensity = (grade.abs() / max_grade).clamp(0, 1)
    threshold = math.radians(2)
    return nominal * grade.abs().cos() + intensity * (
        up_offset * (grade > threshold) + down_offset * (grade < -threshold))


def power_prior(hip_power, knee_power, grade, active, forward_progress,
                foot_separation, *, stride_limit=.20, power_floor=.25):
    """Low-weight directional prior; zero motion/near-zero power cannot earn it.

    Progress gating is detached simulation truth, never an actor observation.
    Work allocation uses the final applied torque, not unclipped PD effort.
    """
    hp = hip_power.clamp_min(0).sum(-1); kp = knee_power.clamp_min(0).sum(-1)
    hn = (-hip_power).clamp_min(0).sum(-1); kn = (-knee_power).clamp_min(0).sum(-1)
    uphill = hp / (hp + kp).clamp_min(power_floor)
    braking = kn / (hn + kn).clamp_min(power_floor)
    stride = torch.exp(-(foot_separation.abs() - stride_limit).clamp_min(0) / .05)
    downhill = .7 * braking + .3 * stride
    gate = active * forward_progress.clamp(0, 1)
    strength = (grade.abs() / math.radians(10)).clamp(0, 1)
    result = torch.where(grade > math.radians(2), uphill,
                         torch.where(grade < -math.radians(2), downhill, 0.))
    return gate * strength * result


def swing_prior(hip, grade, swing, active, progress, beta0, beta1, *, std=.12):
    target = beta0 + beta1 * grade.clamp(0, math.radians(15))
    mask = swing & active[:, None] & (grade[:, None] > math.radians(2))
    score = torch.exp(-((hip - target[:, None]) / std).square())
    return (score * mask).sum(-1) / mask.sum(-1).clamp_min(1) * progress.clamp(0, 1)
