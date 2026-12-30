"""V17 flat walking with paired delay exposures and open-loop straight trials."""
import math

import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.utils.math import quat_apply_inverse

from ..w1196_v2.mdp.rewards import _get_leg_phases
from ..w1196_v6.delay_groups import EpisodeDelaySampler
from ..w1196_v6.env import W1196V6Env
from ..w1196_v14.marching import MarchingCommand


class PairedDelays(EpisodeDelaySampler):
    """Reuse the same moving-segment draws on the left/right-swapped episode."""
    def __init__(self, n, device, bounds, profile):
        super().__init__(n, device, bounds, profile)
        assert list(self.columns) == [f"{s}{i}" for s in "LR" for i in range(1, 7)]
        self.next_swapped = torch.zeros(n, device=device, dtype=torch.bool)
        self.moving_index = torch.zeros(n, device=device, dtype=torch.long)
        # A normal episode lasts 20 s, command holds 10 s. Allow extra releases from standing.
        self.segment_draw = torch.zeros(n, 16, device=device)

    def prepare_commands(self, ids):
        fresh = ids[~self.next_swapped[ids]]
        self.segment_draw[fresh] = torch.rand((len(fresh), 16), device=self.extra.device)
        self.moving_index[ids] = 0

    def resample(self, ids):
        fresh = ids[~self.next_swapped[ids]]
        mirror = ids[self.next_swapped[ids]]
        super().resample(fresh)
        self.extra[mirror] = self.extra[mirror].roll(6, dims=1)
        self.next_swapped[ids] = ~self.next_swapped[ids]


class MillisecondPairs(PairedDelays):
    max_extra_steps = 20

    def __init__(self, n, device, bounds, profile):
        super().__init__(n, device, bounds, profile)
        self.ankle_pair = torch.zeros_like(self.next_swapped)
        self.onset_phase = torch.zeros_like(self.moving_index)

    def prepare_commands(self, ids):
        super().prepare_commands(ids)
        fresh = ids[~self.next_swapped[ids]]
        # Half of pairs whose first moving command is a dedicated straight draw.
        self.ankle_pair[fresh] = ((self.segment_draw[fresh, 0] < .20)
                                  & (torch.rand(len(fresh), device=self.extra.device) < .5))
        self.onset_phase[fresh] = torch.randint(self.period_ticks, (len(fresh),), device=self.extra.device)

    def resample(self, ids):
        special = ids[self.ankle_pair[ids]]
        fresh = special[~self.next_swapped[special]]
        mirrored = special[self.next_swapped[special]]
        previous = self.extra[mirrored].clone()
        super().resample(ids)
        left, right = self.columns["L5"], self.columns["R5"]
        low = torch.randint(11, (len(fresh),), device=self.extra.device, dtype=self.extra.dtype)
        left_slow = torch.rand(len(fresh), device=self.extra.device) < .5
        self.extra[fresh, left] = low + 10 * left_slow.to(low.dtype)
        self.extra[fresh, right] = low + 10 * (~left_slow).to(low.dtype)
        self.extra[mirrored] = previous
        self.extra[mirrored, left] = previous[:, right]
        self.extra[mirrored, right] = previous[:, left]


class PairedEpisodeEnv(W1196V6Env):
    def _reset_idx(self, env_ids):
        if not hasattr(self, "pace_delay_sampler"):
            cls = MillisecondPairs if self.cfg.sim.dt == .001 else PairedDelays
            self.pace_delay_sampler = cls(self.num_envs, self.device,
                self.cfg.pace_extra_delay_steps, self.cfg.pace_randomization_profile)
            self.pace_extra_delay = self.pace_delay_sampler.extra
        delay = self.pace_delay_sampler
        if isinstance(delay, MillisecondPairs):
            sampler = self.command_manager.get_term("base_velocity")
            delay.period_ticks = sampler.period_ticks
        delay.prepare_commands(env_ids)
        if isinstance(delay, MillisecondPairs):
            # Choose the clock offset only at reset. If starting in a standing slot,
            # compensate its remaining ticks so the first moving draw has the paired phase.
            ids = env_ids[delay.ankle_pair[env_ids]]
            tick = self.common_step_counter
            slot = (sampler.phase_offset[ids] + tick) % sampler.cycle_steps
            until_move = (sampler.standing_steps - slot).clamp_min(0)
            sampler.gait_offsets[ids] = (delay.onset_phase[ids] - tick - until_move) % sampler.period_ticks
        super()._reset_idx(env_ids)


class StraightMarchingCommand(MarchingCommand):
    straight_fraction = .20
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.straight = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.origin = torch.zeros_like(self.straight, dtype=torch.float)
        self.cycle_sum_sin = torch.zeros_like(self.origin)
        self.cycle_sum_cos = torch.zeros_like(self.origin)
        self.cycle_age = torch.zeros_like(self.straight, dtype=torch.long)
        self.heading_cost = torch.zeros_like(self.origin)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        moving = env_ids[~self.is_standing_env[env_ids]]
        pairs = self._env.pace_delay_sampler
        idx = pairs.moving_index[moving] % pairs.segment_draw.shape[1]
        draw = pairs.segment_draw[moving, idx]
        pairs.moving_index[moving] += 1
        active_draw = draw[draw < self.straight_fraction]
        active = moving[draw < self.straight_fraction]
        self.straight[env_ids] = False
        self.straight[active] = True
        self.is_heading_env[active] = False
        self.vel_command_b[active, 0] = torch.where(active_draw < .10, .3, torch.where(active_draw < .20, .5, -.3))
        self.vel_command_b[active, 1:] = 0.
        self.origin[active] = self.robot.data.heading_w[active]
        for state in (self.cycle_sum_sin, self.cycle_sum_cos, self.cycle_age, self.heading_cost):
            state[env_ids] = 0

    def cycle_cost(self, scale):
        active = self.straight & ~self.is_standing_env
        error = self.robot.data.heading_w - self.origin
        self.cycle_age += active.long()
        self.cycle_sum_sin += torch.sin(error) * active
        self.cycle_sum_cos += torch.cos(error) * active
        complete = self.cycle_age == self.period_ticks
        drift = torch.atan2(self.cycle_sum_sin, self.cycle_sum_cos)
        self.heading_cost = torch.where(complete, 1. - torch.exp(-(drift / scale).square()), self.heading_cost)
        for state in (self.cycle_sum_sin, self.cycle_sum_cos, self.cycle_age):
            state.masked_fill_(complete, 0)
        return self.heading_cost * active


class BidirectionalStraightCommand(StraightMarchingCommand):
    straight_fraction = .30


def straight_foot_alignment(env, asset_cfg, tolerance_deg, scale_deg):
    from isaaclab.utils.math import quat_apply
    robot = env.scene[asset_cfg.name].data
    rotations = robot.body_link_quat_w[:, asset_cfg.body_ids]
    axis = torch.zeros_like(rotations[..., 1:])
    axis[..., 0] = 1.
    axis = quat_apply(rotations, axis)
    heading = torch.atan2(axis[..., 1], axis[..., 0]) - robot.heading_w[:, None]
    yaw = torch.atan2(heading.sin(), heading.cos())
    separation = yaw[:, 0] - yaw[:, 1]
    aperture = torch.atan2(separation.sin(), separation.cos()).abs()
    tolerance, scale = math.radians(tolerance_deg), math.radians(scale_deg)
    per_foot = ((yaw.abs().amax(1) - tolerance).clamp_min(0) / scale).square()
    between = ((aperture - 2*tolerance).clamp_min(0) / (2*scale)).square()
    cmd = env.command_manager.get_command("base_velocity")
    gate = ((cmd[:, 0].abs() - .05) / .05).clamp(0, 1)
    gate *= (1 - cmd[:, 1].abs() / .06).clamp(0, 1)
    gate *= (1 - cmd[:, 2].abs() / .15).clamp(0, 1)
    return gate * .5 * (per_foot / (1 + per_foot) + between / (1 + between))


def straight_heading(env, scale_rad):
    return env.command_manager.get_term("base_velocity").cycle_cost(scale_rad)


def sole_clearance(env, asset_cfg, target_height):
    robot = env.scene[asset_cfg.name]
    if not hasattr(env, "_sole_capsules_v17"):
        from w1196_v12.sole_geometry import read_soles
        pts, radii = read_soles(env.cfg.scene.robot.spawn.usd_path)
        assert [robot.body_names[i] for i in asset_cfg.body_ids] == ["Link_R6", "Link_L6"]
        env._sole_capsules_v17 = tuple(torch.tensor(v, device=env.device) for v in (pts, radii))
    pts, radii = env._sole_capsules_v17
    quat = robot.data.body_quat_w[:, asset_cfg.body_ids]
    up = torch.zeros_like(quat[..., :3])
    up[..., 2] = 1.
    local_up = quat_apply_inverse(quat, up)
    offset = (torch.einsum("nfc,fpc->nfp", local_up, pts) - radii).amin(-1)
    height = robot.data.body_pos_w[:, asset_cfg.body_ids, 2] + offset - env.scene.env_origins[:, 2:3]
    phase = _get_leg_phases(env)
    swing = ((phase - env.cfg.gait.stance_ratio) / (1 - env.cfg.gait.stance_ratio)).clamp(0, 1)
    # Weight the middle half of swing. Takeoff and touchdown are free.
    gate = torch.sin(torch.pi * ((swing - .25) * 2).clamp(0, 1)).square()
    shortfall = (1. - height / target_height).clamp(0, 1)
    return 1. - (gate * shortfall.square()).mean(1)


def configure(cfg, millisecond=False, align_feet=False):
    cfg.commands.base_velocity.class_type = StraightMarchingCommand
    clearance = cfg.rewards.feet_clearance
    clearance.func = sole_clearance
    clearance.params = dict(asset_cfg=clearance.params["asset_cfg"], target_height=.035)
    cfg.rewards.straight_heading = RewardTermCfg(func=straight_heading, weight=-.35,
                                                 params=dict(scale_rad=math.radians(10)))
    if align_feet:
        cfg.commands.base_velocity.class_type = BidirectionalStraightCommand
        cfg.rewards.straight_foot_alignment = RewardTermCfg(func=straight_foot_alignment, weight=-.35,
            params=dict(asset_cfg=clearance.params["asset_cfg"], tolerance_deg=2., scale_deg=6.))
    if millisecond:
        assert cfg.sim.dt == .005 and cfg.decimation == 4
        cfg.sim.dt = .001
        cfg.decimation = cfg.sim.render_interval = 20
        cfg.pace_extra_delay_steps = (0, 20)
        for name, motor in cfg.scene.robot.actuators.items():
            fitted_s = cfg.pace_parameters["joints"][name]["command_delay_seconds"]
            motor.max_delay = round(fitted_s / cfg.sim.dt) + 20
    return dict(sole_target_m=.035, sole_weight=clearance.weight, ground="flat USD capsule minimum",
                mid_swing_fraction=[.25, .75], dedicated_fraction_of_moving_draws=.30 if align_feet else .20,
                straight_speeds_mps=[.3, .5, -.3] if align_feet else [.3, .5], straight_heading_feedback=False, heading_weight=-.35,
                cycle_heading_scale_deg=10, millisecond_ankle_pairs=millisecond, delay_pair=("same ten joints, swapped 10 ms ankle difference and matched first straight phase on targeted pairs"
                if millisecond else "successive episodes per env, same straight draws, swapped six-axis blocks"))


@torch.no_grad()
def verify_pairs(env):
    """Exercise real command and actuator buffers on two consecutive resets."""
    env.reset()
    delay = env.pace_delay_sampler
    sampler = env.command_manager.get_term("base_velocity")
    if int(delay.next_swapped.sum()) < env.num_envs // 2:
        env.reset()
    eligible = delay.next_swapped.clone()
    first = delay.extra.clone()
    first_cmd = sampler.command.clone()
    special = sampler.straight.clone()
    first_phase = sampler.gait_phase().clone()
    env.reset()
    targeted = delay.ankle_pair & eligible if isinstance(delay, MillisecondPairs) else torch.zeros_like(eligible)
    ordinary = eligible & ~targeted
    torch.testing.assert_close(delay.extra[ordinary], first[ordinary].roll(6, dims=1))
    if isinstance(delay, MillisecondPairs):
        expected = first[targeted].clone()
        left, right = delay.columns["L5"], delay.columns["R5"]
        assert targeted.any() and (expected[:, left] - expected[:, right]).abs().eq(10).all()
        expected[:, [left, right]] = expected[:, [right, left]]
        torch.testing.assert_close(delay.extra[targeted], expected)
        moving = targeted & special
        assert moving.any()
        torch.testing.assert_close(sampler.gait_phase()[moving], first_phase[moving])
        torch.testing.assert_close(first_phase[moving], delay.onset_phase[moving] / sampler.period_ticks)
        assert all(delay.extra[:, i].unique().numel() == 21 for i in range(12))
    assert torch.equal(special[eligible], sampler.straight[eligible])
    paired = eligible & special
    assert paired.any()
    torch.testing.assert_close(first_cmd[paired], sampler.command[paired])
    for joint, actuator in env.scene["robot"].actuators.items():
        fitted = round(env.cfg.pace_parameters['joints'][joint]['command_delay_seconds'] / env.physics_dt)
        for buffer in actuator.delay_buffers.values():
            torch.testing.assert_close(buffer.time_lags, fitted + delay.for_joint(joint), check_dtype=False)
    n = (~sampler.is_standing_env).sum()
    fraction = float(sampler.straight.sum() / n)
    if env.num_envs >= 1024 and abs(fraction - sampler.straight_fraction) >= .05:
        raise ValueError(f"Unexpected straight-moving draw fraction {fraction}")
    return dict(targeted_ankle_pairs_checked=int(targeted.sum()), targeted_straight_phase_checked=int((targeted & special).sum()), physics_dt=env.physics_dt, paired_episodes_checked=int(eligible.sum()), paired_straight_checked=int(paired.sum()),
                all_runtime_actuator_buffers_matched=True, straight_fraction_of_moving=fraction,
                at_reverse03=int((sampler.straight & (sampler.command[:, 0] == -.3)).sum()),
                at_03=int((sampler.straight & (sampler.command[:, 0] == .3)).sum()),
                at_05=int((sampler.straight & (sampler.command[:, 0] == .5)).sum()))
