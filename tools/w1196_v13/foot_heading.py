"""Per-foot toe-in during straight running, with emphasis on landing."""
import math

import torch


WEIGHT = -.65
TOLERANCE = math.radians(3.)
ANGLE_SCALE = math.radians(8.)
LANDING_WINDOW = .080


def central_sole_axis(endpoints):
    # The two middle USD capsule strips are numbered 3 and 4.
    strips = endpoints[:, [5, 7]] - endpoints[:, [4, 6]]
    directions = torch.nn.functional.normalize(strips, dim=-1)
    return (directions * directions[..., :1].sign()).mean(dim=1)


def inward_angles(axes_world, base_heading):
    relative = torch.atan2(axes_world[..., 1], axes_world[..., 0]) - base_heading[:, None]
    yaw = torch.atan2(relative.sin(), relative.cos())
    # Body order is R, L. Positive world yaw turns the right foot in.
    return torch.stack((yaw[:, 0], -yaw[:, 1]), dim=1)


def toe_in_cost(inward, cmd, air, contact, previous_air, planned_air):
    # Blend across command boundaries so starting and braking receive the same
    # signal at a given forward speed. Strong turns and side steps are free.
    forward = ((cmd[:, 0] - .05) / .05).clamp(0., 1.)
    side = (1. - cmd[:, 1].abs() / .08).clamp(0., 1.)
    turn = (1. - cmd[:, 2].abs() / .15).clamp(0., 1.)
    late_air = ((air / planned_air - .50) / .20).clamp(0., 1.)
    # The measured contact clock starts at touchdown even for an early or
    # late step. Exclude contact chatter and decay over the initial loading.
    loading = (contact > 0.) * (previous_air >= .04) * ((LANDING_WINDOW - contact) / .04).clamp(0., 1.)
    phase_weight = .25 + .75 * torch.maximum(late_air, loading)
    excess = ((inward - TOLERANCE).clamp_min(0.) / ANGLE_SCALE).square()
    foot_cost = phase_weight * excess / (1. + excess)
    return forward * side * turn * foot_cost.mean(dim=1)


def inward_foot_heading(env):
    """Signed inward angle in radians, one value per foot in R, L order."""
    from isaaclab.utils.math import quat_apply
    term = env.command_manager.get_term('base_velocity')
    asset = env.scene['robot'].data
    quats = asset.body_link_quat_w[:, term.foot_ids]
    if not hasattr(term, 'sole_heading_axes'):
        term.sole_heading_axes = central_sole_axis(term.endpoints)
    axes_world = quat_apply(quats, term.sole_heading_axes.expand(quats.shape[:-1] + (3,)))
    return inward_angles(axes_world, asset.heading_w)


def landing_toe_in(env, sensor_cfg):
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v10.running_math import duty_from_command
    term = env.command_manager.get_term('base_velocity')
    sensor = env.scene.sensors[sensor_cfg.name].data
    ids = sensor_cfg.body_ids
    planned_air = env.cfg.gait.period * (1. - duty_from_command(term.command))
    return toe_in_cost(inward_foot_heading(env), term.command,
                       sensor.current_air_time[:, ids], sensor.current_contact_time[:, ids],
                       sensor.last_air_time[:, ids], planned_air)


def configure(cfg, contract):
    from isaaclab.managers import RewardTermCfg

    cfg.rewards.landing_toe_in = RewardTermCfg(func=landing_toe_in, weight=WEIGHT,
        params={'sensor_cfg': cfg.rewards.support_transfer.params['sensor_cfg']})
    contract['landing_toe_in'] = dict(
        weight=WEIGHT, tolerance_deg=3., scale_deg=8., foot_order=['R','L'],
        heading='central two sole capsules relative to horizontal pelvis heading, inward positive',
        forward_ramp_mps=[.05, .10], lateral_fade_mps=.08, yaw_fade_radps=.15,
        regular_phase_weight=.25, late_swing_ramp_fraction=[.50, .70],
        early_contact_window_s=LANDING_WINDOW, early_contact_fade_from_s=.04, min_prior_air_s=.04)


def verify_math(device='cpu'):
    angle = math.radians(12.)
    heading = torch.tensor([0., 2.9, -3.05], device=device)
    yaw = heading[:, None] + heading.new_tensor([angle, -angle])
    axes = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=-1)
    angles = inward_angles(axes, heading)
    torch.testing.assert_close(angles, torch.full_like(angles, angle))

    # Rows separate right-only, left-only, bilateral, acceptable and outward
    # headings, pronounced side steps/turns/reverse, and touchdown timing.
    headings = angles.new_zeros(12, 2)
    headings[0, 0] = headings[1, 1] = angle
    headings[2:] = angle
    headings[3] = math.radians(2.)
    headings[4] = -angle
    cmd = headings.new_zeros(12, 3)
    cmd[:, 0] = .6
    cmd[5, 1], cmd[6, 2], cmd[7, 0] = .15, .25, -.2
    air = torch.full_like(headings, .21)
    contact = torch.zeros_like(headings)
    prior = torch.full_like(headings, .20)
    # Row 8 early measured contact; 9 established stance; 10 early swing;
    # 11 short air-time chatter with no priority for the contact.
    air[8:] = 0.
    contact[8], contact[9], air[10], contact[11] = .02, .18, .02, .02
    prior[11] = .01
    cost = toe_in_cost(headings, cmd, air, contact, prior, headings.new_full((12,1), .30))
    torch.testing.assert_close(cost[0], cost[1])
    torch.testing.assert_close(cost[2], 2. * cost[0])
    assert cost[0] > 0. and not cost[3:8].any()
    torch.testing.assert_close(cost[2], cost[8])
    torch.testing.assert_close(cost[9:], (.25 * cost[8]).expand(3))
    return dict(signed_per_foot_and_heading_wrap=True, mirrored_side_and_command_gates=True,
                measured_air_and_landing_priority=True)


def verify(env):
    term = env.command_manager.get_term('base_velocity')
    cfg = env.reward_manager.get_term_cfg('landing_toe_in')
    sensor_cfg = cfg.params['sensor_cfg']
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids
    names = sensor.body_names[ids] if isinstance(ids, slice) else [sensor.body_names[i] for i in ids]
    assert names == [env.scene['robot'].body_names[i] for i in term.foot_ids] == ['Link_R6', 'Link_L6']
    assert (central_sole_axis(term.endpoints)[:, 0] > .99).all()
    assert cfg.weight == WEIGHT and torch.isfinite(cfg.func(env, **cfg.params)).all()
    return dict(foot_order=names, **verify_math(env.device))
