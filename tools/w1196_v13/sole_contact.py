"""Lateral sole leveling during loaded midstance in straight V13 forward running."""
import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.utils.math import quat_apply
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10.running_math import duty_from_command


def edge_height_difference(quaternion, endpoints):
    # Two endpoints per capsule. Strips 1 and 6 are the outer and inner edges
    # on both feet, with mirrored coordinates in their respective link frames.
    span = endpoints[:, :2].mean(1) - endpoints[:, -2:].mean(1)
    return quat_apply(quaternion, span.expand(quaternion.shape[:-1] + (3,)))[..., 2]


def midstance_cost(edge_height, stance_fraction, load_fraction, command, tolerance, scale):
    straight = (command[:, 0] >= .10) & (command[:, 1].abs() < .05) & (command[:, 2].abs() < .10)
    # Time since measured touchdown, normalized by the commanded stance duration.
    window = ((stance_fraction - .25) / .10).clamp(0., 1.) * ((.75 - stance_fraction) / .10).clamp(0., 1.)
    excess = (edge_height.abs() - tolerance).clamp_min(0.)
    cost = excess / (scale + excess)
    return straight * (cost * window * (load_fraction >= .20)).amax(dim=1)


def support_edge_height(env, sensor_cfg, tolerance, scale):
    term = env.command_manager.get_term('base_velocity')
    data = env.scene.sensors[sensor_cfg.name].data
    ids = sensor_cfg.body_ids
    elapsed = data.current_contact_time[:, ids]
    duration = env.cfg.gait.period * duty_from_command(term.command)
    vertical = data.net_forces_w[:, ids, 2]
    quat = env.scene['robot'].data.body_link_quat_w[:, term.foot_ids]
    height = edge_height_difference(quat, term.endpoints)
    return midstance_cost(height, elapsed / duration, vertical / term.weight_N[:, None].clamp_min(1.),
                          term.command, tolerance, scale)


def configure(cfg, contract):
    cfg.rewards.midstance_sole_edge = RewardTermCfg(
        func=support_edge_height, weight=-.30,
        params=dict(sensor_cfg=cfg.rewards.support_transfer.params['sensor_cfg'], tolerance=.001, scale=.003))
    contract.update(variant='flat_running_fixed050_midstance_sole_edge', midstance_sole_edge=dict(
        weight=-.30, tolerance_m=.001, excess_scale_m=.003, min_vertical_bodyweight=.20,
        contact_clock='measured since touchdown / planned stance duration',
        stance_fraction=[.25, .75], ramp_fraction=.10, min_forward_mps=.10,
        max_abs_lateral_mps=.05, max_abs_yaw_rad_s=.10, terrain='flat'))


def verify(env):
    term = env.command_manager.get_term('base_velocity')
    reward = env.reward_manager.get_term_cfg('midstance_sole_edge')
    cfg = reward.params['sensor_cfg']
    sensor = env.scene.sensors[cfg.name]
    names = sensor.body_names[cfg.body_ids] if isinstance(cfg.body_ids, slice) else [sensor.body_names[i] for i in cfg.body_ids]
    assert names == [env.scene['robot'].body_names[i] for i in term.foot_ids] == ['Link_R6', 'Link_L6']
    span = term.endpoints[:, :2].mean(1) - term.endpoints[:, -2:].mean(1)
    torch.testing.assert_close(span[:, 1], span.new_tensor([-.078, .078]), rtol=1e-4, atol=1e-6)
    quat = span.new_zeros(1, 2, 4)
    quat[..., 0] = 1.
    assert edge_height_difference(quat, term.endpoints).abs().max() < 1.e-6
    angle = span.new_tensor(.04)
    quat[..., 0] = torch.cos(angle/2); quat[..., 1] = torch.sin(angle/2)
    height = edge_height_difference(quat, term.endpoints)
    assert height[0,0] < -.003 and height[0,1] > .003
    frac = span.new_full((10,2), .50)
    frac[1] = .2; frac[2] = .80
    load = torch.ones_like(frac); load[3] = .19
    cmd = span.new_zeros(10,3); cmd[:,0] = .5
    cmd[4,0] = 0.; cmd[5,0] = -.3; cmd[6,1] = .3; cmd[7,2] = .4
    offsets = height.repeat(10,1); offsets[8] = .0009; offsets[9] *= -1.
    cost = midstance_cost(offsets, frac, load, cmd, reward.params['tolerance'], reward.params['scale'])
    assert not cost[1:9].any() and 0. < cost[0] < 1.
    torch.testing.assert_close(cost[0],cost[9])
    assert reward.weight == -.30 and torch.isfinite(reward.func(env, **reward.params)).all()
    return dict(foot_order=names, signed_edge_span_y_m=span[:,1].tolist(),
                contact_load_phase_command_gates_verified=True, mirrored_geometry_and_deadband_verified=True)
