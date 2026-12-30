"""Pure tensor costs, separated from Isaac for counterexample and mirror tests.

Angles are radians, distances metres. All costs are nonnegative and bounded;
reward weights supply their sign. Tolerances are soft bands, never joint targets.
"""
import math
import torch


def excess(value, tolerance, scale):
    return ((value.abs() - tolerance).clamp_min(0.) / scale).square().clamp_max(4.)


def posture_cost(gravity, command):
    pitch = torch.asin(gravity[:, 0].clamp(-1., 1.))
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    pitch_band = math.radians(3.) + math.radians(5.) * (command[:, 0].abs() / .6).clamp_max(1.)
    return excess(pitch, pitch_band, math.radians(12.)) + excess(roll, math.radians(5.), math.radians(10.))


def height_cost(height):
    error = (.49 - height).clamp_min(0.) + (height - .535).clamp_min(0.)
    return (error / .05).square().clamp_max(4.)


def foot_yaw_cost(yaw, command):
    band = math.radians(8.) + math.radians(12.) * command[:, 2].abs().clamp_max(1.)
    return excess(yaw, band[:, None], math.radians(15.)).mean(-1)


def stance_knee_cost(knee, stance):
    # Do not demand straight/locked knees; free the swing knee completely.
    return (((knee - .85).clamp_min(0.) / .35).square().clamp_max(4.) * stance).sum(-1) / stance.sum(-1).clamp_min(1.)


def footprint_gap(position_xy, forward_xy):
    """Signed separating-axis gap of conservative projected sole rectangles.

    Feet are [R,L]. Rectangle in each foot frame: x=[-.05,.16], y=[-.045,.045].
    A negative result means projected overlap; this is not a contact sensor.
    Keeping a horizontal margin also discourages crossing one foot over the other.
    """
    forward = torch.nn.functional.normalize(forward_xy, dim=-1, eps=1e-6)
    lateral = torch.stack((-forward[..., 1], forward[..., 0]), -1)
    center = position_xy + .055 * forward
    delta = center[:, 1] - center[:, 0]
    axes = torch.stack((forward[:, 0], lateral[:, 0], forward[:, 1], lateral[:, 1]), 1)
    radius = (.105 * (axes[:, :, None] * forward[:, None]).sum(-1).abs()
              + .045 * (axes[:, :, None] * lateral[:, None]).sum(-1).abs()).sum(-1)
    return ((axes * delta[:, None]).sum(-1).abs() - radius).amax(-1)


def foot_gap_cost(gap, signed_lateral_distance):
    margin = ((.025 - gap).clamp_min(0.) / .04).square().clamp_max(4.)
    crossed = ((.10 - signed_lateral_distance).clamp_min(0.) / .08).square().clamp_max(4.)
    return margin + crossed


def width_cost(signed_distance):
    # A band allows lateral steps; unlike the old target-distance term it does
    # not demand a single stance width at every phase.
    error = (.18 - signed_distance).clamp_min(0.) + (signed_distance - .32).clamp_min(0.)
    return (error / .08).square().clamp_max(4.)


def clearance_reward(height, phases, command, stance_ratio=.55):
    progress = ((phases - stance_ratio) / (1. - stance_ratio)).clamp(0., 1.)
    window = torch.sin(torch.pi * progress).square()
    # Lower than V9's unconditional 6 cm shortfall target; bounded height target
    # penalizes both dragging and unnecessary high kicks.
    amplitude = .035 + .01 * (torch.linalg.vector_norm(command[:, :2], dim=-1) / .6).clamp_max(1.)
    desired = amplitude[:, None] * torch.sin(torch.pi * progress)
    score = torch.exp(-((height - desired) / .025).square())
    return (window * score).sum(-1) / window.sum(-1).clamp_min(1.)
