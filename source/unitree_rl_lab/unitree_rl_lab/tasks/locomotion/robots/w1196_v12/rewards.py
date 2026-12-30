"""V12 uses the lowest point of each foot's six USD collision capsules."""
import math
import torch
from ..w1196_v10 import rewards as base
from ..w1196_v10.running_math import duty_from_command
from ..w1196_v10 import posture_math, transition_rewards

NEAR_HEIGHT_DELTA_M = .02
SEPARATED_HEIGHT_DELTA_M = .05
SEPARATED_MARGIN_M = .025
GAP_ERROR_SCALE_M = .025

def forward_weight(cmd):
    speed = ((cmd[:, 0] - .30) / .30).clamp(0., 1.)
    side = ((.30 - cmd[:, 1].abs()) / .20).clamp(0., 1.)
    turn = ((.60 - cmd[:, 2].abs()) / .40).clamp(0., 1.)
    return speed * side * turn

def gap_cost(gap, relative_height, margin):
    # The original horizontal margin stays active at every height. Increase it
    # near the support foot, even if a slipping foot is out of gait phase.
    blend = ((relative_height.abs() - NEAR_HEIGHT_DELTA_M)
             / (SEPARATED_HEIGHT_DELTA_M - NEAR_HEIGHT_DELTA_M)).clamp(0., 1.)
    required = torch.lerp(torch.full_like(gap, margin), torch.full_like(gap, SEPARATED_MARGIN_M), blend)
    return ((required - gap).clamp_min(0.) / GAP_ERROR_SCALE_M).square().clamp_max(9.)

def foot_gap(env, asset_cfg, margin):
    term = env.command_manager.get_term('base_velocity')
    height = term.sole_height()
    _, gap, _ = base.foot_geometry(env, asset_cfg)
    return gap_cost(gap, height[:, 0] - height[:, 1], margin)

def clearance(env, asset_cfg, target):
    term = env.command_manager.get_term('base_velocity')
    height = term.sole_height()
    cmd = term.command
    duty = duty_from_command(cmd)
    swing = ((base.phases(env) - duty) / (1. - duty)).clamp(0., 1.)
    lift = torch.sin(torch.pi * swing).square()
    # Preserve the V10 objective off fast forward. At speed, score the swing
    # foot explicitly so a correctly planted other foot cannot dilute the cost.
    ankle = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    old_h = ankle - env.scene.env_origins[:, None, 2] - .015
    original = torch.exp(-((old_h - .05 * lift) / .035).square()).mean(1)
    shortfall = (target * lift - height).clamp_min(0.)
    shortage = (shortfall / .015).square().clamp_max(6.) * lift
    return original - forward_weight(cmd) * shortage.amax(1)

def swing_peak(command):
    speed = command[:, :2].norm(dim=1, keepdim=True).clamp(max=.6)
    return .035 + (.020 / .6) * speed

def swing_quality(phase, duty, command, height, air_time):
    # Use the actual sole and continuous unloaded time of the scheduled foot.
    peak = swing_peak(command)
    swing = ((phase - duty) / (1. - duty)).clamp(0., 1.)
    lift = torch.sin(torch.pi * swing).square()
    height_fraction = (height / (peak * lift).clamp_min(.001)).clamp(0., 1.)
    air_fraction = (air_time / .060).clamp(0., 1.)
    quality = .25 * (height_fraction + air_fraction) + .5 * height_fraction * air_fraction
    return -((1. - quality) * lift).amax(1)

def swing_clearance(env, sensor_cfg):
    term = env.command_manager.get_term('base_velocity')
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    return swing_quality(base.phases(env), duty_from_command(term.command), term.command, term.sole_height(), air)

def single_support_load(phase, duty, forces, weight_N, command):
    # Saturate each physics sample before averaging so a short impact cannot
    # replace carrying weight through the single-support interval.
    stance = phase < duty
    single = stance & ~stance.flip((1,))
    load = (forces[..., 2] / weight_N[:, None, None]).clamp(0., 1.)
    unloaded_other = (forces.norm(dim=-1) <= 5.).flip((-1,))
    carry = (load * unloaded_other).mean(dim=1)
    forward = torch.clamp(command[:, 0] / .1, 0., 1.)
    straight = torch.exp(-(command[:, 1]/.10).square() - (command[:, 2]/.30).square())
    return (single * carry).sum(1) * forward * straight

def support_transfer(env, sensor_cfg):
    term = env.command_manager.get_term('base_velocity')
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    return single_support_load(base.phases(env), duty_from_command(term.command), forces, term.weight_N, term.command)

def orientation(env):
    term = env.command_manager.get_term('base_velocity')
    gravity = env.scene['robot'].data.projected_gravity_b
    pitch = gravity[:, 0].clamp(-1., 1.).asin()
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    lean = torch.atan(term.longitudinal_accel / 9.81)
    # +pitch rotates the upright body toward +X. Braking keeps the
    # acceleration-based reference, including while the command slews to zero.
    cruising = (term.longitudinal_accel.abs() < .001) & ~term.recovering
    allowance = math.radians(6.) * forward_weight(term.command) * cruising
    error = pitch - lean
    excess = (-error).clamp_min(0.) + (error - allowance).clamp_min(0.)
    cost = (excess / math.radians(12.)).square() + (roll / math.radians(10.)).square()
    straight = torch.maximum(transition_rewards.straight_weight(term.command), term.recovering.float())
    return straight * cost.clamp_max(4.) + (1.-straight) * posture_math.orientation_cost(gravity, term.command)
