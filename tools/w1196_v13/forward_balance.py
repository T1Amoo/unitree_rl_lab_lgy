"""V13 high-speed straight-running costs, in the horizontal pelvis-heading frame."""
import math

import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.utils.math import quat_apply
from w1196_v13.recovery import sole_forward_positions

TOE_TOLERANCE = math.radians(6.)
TOE_SCALE = math.radians(10.)
TOE_TIME_CONSTANT = .25
TOE_WEIGHT = -.8
PLACEMENT_WEIGHT = -1.2
POSITION_SCALE = .08
LANDING_MARGIN = .02
LOAD_WINDOW = .10
MIN_AIR_TIME = .04


def robust_square(x):
    """Quadratic near the tolerated region, with a linear tail for large errors."""
    return torch.where(x < 1., x.square(), 2.*x - 1.)


class SustainedToeAngle(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mean_angle = torch.zeros(env.num_envs, device=env.device)
        self.alpha = -math.expm1(-env.step_dt / TOE_TIME_CONSTANT)

    def reset(self, env_ids=None):
        self.mean_angle[slice(None) if env_ids is None else env_ids] = 0.

    def update(self, yaw_difference, cruise):
        angle = torch.atan2(yaw_difference.sin(), yaw_difference.cos()).abs()
        self.mean_angle.copy_(torch.where(cruise, self.mean_angle.lerp(angle, self.alpha), 0.))
        excess = (self.mean_angle - TOE_TOLERANCE).clamp_min(0.)
        return robust_square(excess / TOE_SCALE)

    def __call__(self, env):
        term = env.command_manager.get_term('base_velocity')
        quats = env.scene['robot'].data.body_link_quat_w[:, term.foot_ids]
        forward = torch.zeros_like(quats[..., 1:])
        forward[..., 0] = 1.
        axes = quat_apply(quats, forward)
        yaws = torch.atan2(axes[..., 1], axes[..., 0])
        return self.update(yaws[:, 1] - yaws[:, 0], term.cruise() & term.active)


def placement_cost(cruise, pitch, foot_x, new_load):
    # A rear stance foot is normal. Apply the continuous shortage only if even
    # the leading sole is behind the pelvis; assess each newly loaded sole separately.
    lean = ((pitch - math.radians(4.)) / math.radians(4.)).clamp(0., 1.)
    rear = (-foot_x.amax(1)).clamp_min(0.) / POSITION_SCALE
    short_landing = (LANDING_MARGIN - foot_x).clamp_min(0.) / POSITION_SCALE
    load_cost = (robust_square(short_landing) * new_load).amax(1)
    return cruise * lean * (robust_square(rear) + load_cost)


def forward_foot_placement(env, sensor_cfg):
    term = env.command_manager.get_term('base_velocity')
    sensor = env.scene.sensors[sensor_cfg.name].data
    feet = sensor_cfg.body_ids
    time_on_ground = sensor.current_contact_time[:, feet]
    vertical = sensor.net_forces_w_history[:, :, feet, 2]
    loaded = (vertical > .25 * term.weight_N[:, None, None]).float().mean(1) >= .75
    new_load = loaded & (time_on_ground > 0.) & (time_on_ground <= LOAD_WINDOW)
    new_load &= sensor.last_air_time[:, feet] >= MIN_AIR_TIME
    data = env.scene['robot'].data
    pitch = data.projected_gravity_b[:, 0].clamp(-1., 1.).asin()
    return placement_cost(term.cruise() & term.active, pitch, sole_forward_positions(term, data), new_load)


def configure(cfg, contract):
    cfg.rewards.sustained_toe_angle = RewardTermCfg(func=SustainedToeAngle, weight=TOE_WEIGHT)
    cfg.rewards.forward_foot_placement = RewardTermCfg(
        func=forward_foot_placement, weight=PLACEMENT_WEIGHT,
        params={'sensor_cfg': cfg.rewards.support_transfer.params['sensor_cfg']})
    contract.update(variant='flat_running_fixed050_forward_balance',
                    forward_balance=dict(toe_weight=TOE_WEIGHT, toe_tolerance_deg=6., toe_scale_deg=10.,
                        toe_angle_ema_seconds=TOE_TIME_CONSTANT, placement_weight=PLACEMENT_WEIGHT,
                        pitch_onset_deg=4., pitch_full_deg=8., rear_margin_m=0.,
                        landing_margin_m=LANDING_MARGIN, shortage_scale_m=POSITION_SCALE,
                        new_load_window_s=LOAD_WINDOW, minimum_prior_air_s=MIN_AIR_TIME,
                        minimum_load_bodyweight=.25, minimum_loaded_samples_of_four=3,
                        command_gate='V13 fast straight cruise'))


def verify(env):
    term = env.command_manager.get_term('base_velocity')
    toe = env.reward_manager.get_term_cfg('sustained_toe_angle').func
    placement = env.reward_manager.get_term_cfg('forward_foot_placement')
    sensor_cfg = placement.params['sensor_cfg']
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids
    selected = sensor.body_names[ids] if isinstance(ids, slice) else [sensor.body_names[i] for i in ids]
    assert selected == ['Link_R6', 'Link_L6']
    assert sensor.data.current_contact_time is not None and sensor.data.last_air_time is not None
    assert env.reward_manager.get_term_cfg('sustained_toe_angle').weight == TOE_WEIGHT
    assert placement.weight == PLACEMENT_WEIGHT
    assert not term.active and not toe(env).any() and not placement.func(env, **placement.params).any()

    angles = torch.full_like(term.peak, math.radians(15.))
    angles[1] *= -1.
    cruise = torch.ones_like(angles, dtype=torch.bool)
    cruise[2] = False
    for _ in range(50):
        penalty = toe.update(angles, cruise)
    assert penalty[0] > .5 and penalty[2] == 0
    torch.testing.assert_close(penalty[0], penalty[1])
    toe.reset([0]); assert toe.mean_angle[0] == 0 and toe.mean_angle[1] > 0
    toe.reset(); assert not toe.mean_angle.any()

    feet = angles.new_tensor([[-.12, -.04], [-.12, .04], [.04, -.12]]).repeat(3, 1)
    pitch = torch.full_like(feet[:, 0], math.radians(9.))
    pitch[6] = math.radians(3.)
    eligible = torch.ones_like(pitch, dtype=torch.bool)
    eligible[7] = False
    contact = torch.zeros_like(feet, dtype=torch.bool)
    contact[3:5, 0] = True
    contact[5, 1] = True
    cost = placement_cost(eligible, pitch, feet, contact)
    assert cost[0] > 0 and cost[1] == cost[2] == 0 and cost[3] > cost[0]
    assert cost[4] == cost[5] > 0 and cost[6] == cost[7] == 0
    return dict(real_sensor_RL_order_checked=True, reward_weights_checked=True,
                sustained_inward_and_outward_checked=True, partial_reset_checked=True,
                rear_sole_shortage_and_loaded_foot_checked=True, cruise_and_pitch_gates_checked=True)
