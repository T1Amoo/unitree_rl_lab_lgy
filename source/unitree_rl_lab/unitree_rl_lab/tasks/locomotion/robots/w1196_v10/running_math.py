"""Periodic force/velocity composition for W1196; no simulator dependency."""
import math
import torch

# Soft geometry constraints apply at every phase and for every command.
MIN_FOOT_WIDTH = .18
MIN_FOOT_GAP = .025


def foot_width_cost(signed_width):
    narrow = (torch.relu(MIN_FOOT_WIDTH-signed_width)/.08).square().clamp(max=4.)
    crossed = (torch.relu(-signed_width)/.08).square().clamp(max=4.)
    return narrow+crossed


def foot_gap_cost(gap):
    return (torch.relu(MIN_FOOT_GAP-gap)/.04).square().clamp(max=4.)


def stance_weight(phases, duty, transition=.025):
    # Circular distance gives a continuous boundary at phase 0 as well as duty.
    distance = torch.remainder(phases-duty/2+.5, 1.)-.5
    return torch.sigmoid((duty/2-distance.abs())/transition)


def duty_from_command(command):
    speed = torch.linalg.vector_norm(command[:, :2],dim=-1)
    return (.55-.15*((speed-.3)/.2).clamp(0.,1.))[:, None]


def periodic_score(phases, duty, force, speed):
    stance = stance_weight(phases, duty)
    # Swing feet should have no force; stance feet should have no ground speed.
    force_cost = 1.-torch.exp(-force/40.)
    speed_cost = 1.-torch.exp(-speed/.2)
    return 1.-((1.-stance)*force_cost+stance*speed_cost).mean(-1)
