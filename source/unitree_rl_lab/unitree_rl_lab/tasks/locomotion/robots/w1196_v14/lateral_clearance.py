"""Projected sole-envelope clearance for W1196 lateral walking."""


def clearance_cost(gap, command, margin):
    x, y, yaw = command.abs().unbind(dim=-1)
    # Compare turn commands at their full-scale 1 rad/s to lateral full-scale 0.3 m/s.
    dominant = (y > x) & (y >= .30 * yaw)
    blend = ((y - .10) / .10).clamp(0., 1.)
    shortfall = ((margin - gap) / margin).clamp(0., 2.)
    return dominant * blend * shortfall.square()


def lateral_sole_gap(env, asset_cfg, margin):
    from ..w1196_v10.rewards import foot_geometry

    _, gap, _ = foot_geometry(env, asset_cfg)
    return clearance_cost(gap, env.command_manager.get_command("base_velocity"), margin)


def mixed_clearance_cost(gap, command, margin, critical_margin, critical_scale, full_weight_vy, ramp_width=None):
    """Quadratic shoulders at both distance thresholds, faded in on lateral command magnitude."""
    lateral = (command[..., 1].abs() / full_weight_vy).clamp(0., 1.)
    blend = lateral.square() * (3. - 2. * lateral)
    if ramp_width is not None:
        # Keep a gradient through projected overlap as well as at the 2 cm floor.
        outer = ((margin - gap) / ramp_width).clamp_min(0.)
        inner = ((critical_margin - gap) / critical_margin).clamp_min(0.)
        return blend * (outer.square() + critical_scale * inner.square())
    shortfall = ((margin - gap) / margin).clamp(0., 2.)
    critical = ((critical_margin - gap) / critical_margin).clamp(0., 2.)
    return blend * (shortfall.square() + critical_scale * critical.square())


def mixed_lateral_sole_gap(env, asset_cfg, margin, critical_margin, critical_scale, full_weight_vy, ramp_width=None):
    from ..w1196_v10.rewards import foot_geometry

    _, gap, _ = foot_geometry(env, asset_cfg)
    return mixed_clearance_cost(gap, env.command_manager.get_command("base_velocity"),
                                margin, critical_margin, critical_scale, full_weight_vy, ramp_width)
