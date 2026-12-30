"""Phase-free, direction-specific first and second steps from a settled stance."""
import math

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse

from ..w1196_v14.disturbances import relaxation
from .commands import LeggedLabVelocityCommand


class TwoStepCommand(LeggedLabVelocityCommand):
    """Reserve a quarter of ten-second blocks for a two-second hold and a six-axis start."""
    block_fraction = .25

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.axis_command = torch.zeros_like(self.vel_command_b)
        self.start_tick = torch.full_like(self.command_counter, -1000000)
        self.release_tick = torch.zeros_like(self.command_counter)
        self.pending = torch.zeros_like(self.is_standing_env)
        self.axis_active = torch.zeros_like(self.is_standing_env)
        self.settled_ticks = torch.zeros_like(self.command_counter)
        self.starts_by_direction = torch.zeros(6, device=self.device)
        self.sensor = env.scene.sensors['contact_forces']
        self.feet = self.sensor.find_bodies(['Link_R6', 'Link_L6'], preserve_order=True)[0]

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.start_tick[env_ids] = -1000000
        self.axis_active[env_ids] = False
        self.settled_ticks[env_ids] = 0
        super()._resample_command(env_ids)
        self.pending[env_ids] = torch.rand(len(env_ids), device=self.device) < self.block_fraction
        ids = env_ids[self.pending[env_ids]]
        axis = torch.randint(3, (len(ids),), device=self.device)
        positive = torch.randint(2, (len(ids),), device=self.device)
        ranges = self.cfg.ranges
        limits = self.vel_command_b.new_tensor([ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z])
        self.axis_command[ids] = 0.
        self.axis_command[ids, axis] = limits[axis, positive] * (.5 + .5 * torch.rand(len(ids), device=self.device))
        self.release_tick[ids] = self._env.common_step_counter + round(2. / self._env.step_dt)
        self.standing_since[ids] = self._env.common_step_counter
        self.is_standing_env[ids] = True
        self.vel_command_b[ids] = 0.

    def _update_command(self):
        env = self._env
        data = self.robot.data
        loads = self.sensor.data.net_forces_w[:, self.feet, 2].clamp_min(0.)
        ready = ((loads.min(1).values > .15 * loads.sum(1)) & (loads.sum(1) > 20.)
                 & (data.root_lin_vel_w[:, :2].norm(dim=1) < .15)
                 & (data.root_ang_vel_w[:, 2].abs() < .30)
                 & (data.projected_gravity_b[:, :2].norm(dim=1) < math.sin(math.radians(8)))
                 & (relaxation(env) <= 0.))
        self.settled_ticks = torch.where(self.pending & ready, self.settled_ticks + 1, 0)
        due = self.pending & (env.common_step_counter >= self.release_tick)
        start = due & (self.settled_ticks >= 3)
        # A disturbed start still practices its command after 3s, without a standing-start bonus.
        release = start | (due & (env.common_step_counter >= self.release_tick + round(1. / env.step_dt)))
        self.axis_active |= release
        self.is_standing_env &= ~release
        self.pending &= ~release
        self.start_tick = torch.where(start, env.common_step_counter, self.start_tick)
        super()._update_command()
        axis = self.axis_command.abs().argmax(1)
        code = 2 * axis + (self.axis_command.sum(1) > 0).long()
        self.starts_by_direction.scatter_add_(0, code, start.float())
        log = env.extras.get("log")
        if log is not None:
            log["V16_start/min_direction_starts_total"] = self.starts_by_direction.min()

    def _apply_heading_and_stand(self, env_ids):
        super()._apply_heading_and_stand(env_ids)
        self.vel_command_b[env_ids] = torch.where(self.axis_active[env_ids, None], self.axis_command[env_ids],
                                                  self.vel_command_b[env_ids])


class ActiveStartCommand(TwoStepCommand):
    """Track genuine command onsets, including ordinary resampling after a quiet hold."""
    block_fraction = .35

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.quiet_ticks = torch.zeros_like(self.command_counter)
        self.start_command = torch.zeros_like(self.vel_command_b)

    def _resample_command(self, env_ids):
        # A reset is a new episode, not an onset from the previous standing pose.
        self.quiet_ticks[env_ids] = torch.where(self.command_counter[env_ids] == 0, 0, self.quiet_ticks[env_ids])
        super()._resample_command(env_ids)

    def _update_command(self):
        super()._update_command()
        env = self._env
        moving = self.vel_command_b.abs().amax(dim=1) > .025
        onset = moving & (self.quiet_ticks >= round(.5 / env.step_dt)) & (relaxation(env) <= 0.)
        self.start_tick = torch.where(onset, env.common_step_counter, self.start_tick)
        self.start_command = torch.where(onset[:, None], self.vel_command_b, self.start_command)
        self.quiet_ticks = torch.where(self.is_standing_env, self.quiet_ticks + 1, 0)


class DirectionalStartCommand(ActiveStartCommand):
    """Add slow and full forward starts to the existing six-axis sampler."""
    directional_exchange = True

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ids = ids[self.pending[ids] & (self.axis_command[ids, 0] > 0.)]
        bucket = torch.randint(4, (len(ids),), device=self.device)
        levels = self.axis_command.new_tensor([.05, .10, self.cfg.ranges.lin_vel_x[1]])
        self.axis_command[ids, 0] = torch.where(bucket < 3, levels[bucket.clamp_max(2)], self.axis_command[ids, 0])


def exchange_axis(cmd):
    """Signed target axis for slow straight, reverse, lateral and pure yaw commands."""
    x, y, yaw = cmd.unbind(1)
    straight = (x.abs() > .025) & (x < .15) & (y.abs() < .25*x.abs()) & (yaw.abs() < .1)
    side = (y.abs() > .025) & (x.abs() < .25*y.abs()) & (yaw.abs() < .1)
    turning = (cmd[:, :2].norm(dim=1) < .025) & (yaw.abs() >= .1)
    return (straight*x.sign() + side*2*y.sign() + turning*3*yaw.sign()).long()


def near_forward(cmd, minimum=.05):
    return (cmd[:, 0] > minimum) & (cmd[:, 1].abs() < .25 * cmd[:, 0]) & (cmd[:, 2].abs() < .1)


def forward_start_lean(env, threshold_deg: float, scale_deg: float, duration_s: float,
                       linear_tail=False, post_lift_threshold_deg=None, post_lift_scale_deg=None,
                       post_lift_weight_ratio=None):
    term = env.command_manager.get_term("base_velocity")
    minimum_forward = .025 if getattr(term, "directional_exchange", False) else .05
    age = (env.common_step_counter - term.start_tick) * env.step_dt
    forward = near_forward(term.start_command, minimum_forward)
    eligible = forward & (age <= duration_s) & (relaxation(env) <= 0.)
    pitch_deg = torch.rad2deg(env.scene["robot"].data.projected_gravity_b[:, 0].clamp(-1., 1.).asin())

    def cost(threshold, scale):
        excess = (pitch_deg - threshold).clamp_min(0.) / scale
        value = excess.clamp_max(1.).square()
        return value + 2. * (excess - 1.).clamp_min(0.) if linear_tail else value

    if post_lift_threshold_deg is None:
        return torch.where(eligible, cost(threshold_deg, scale_deg), 0.)

    # FirstTwoSteps updates this latch on the same physics sample as verified lift.
    steps = env.reward_manager.get_term_cfg("first_two_steps").func
    forward = forward & near_forward(term.vel_command_b, minimum_forward) & (term.start_tick >= 0)
    forward &= (relaxation(env) <= 0.) & ~env.termination_manager.terminated
    prelift = forward & steps.waiting_for_lift
    after_lift = forward & ~steps.waiting_for_lift & (age <= duration_s)
    return (prelift * cost(threshold_deg, scale_deg)
            + after_lift * post_lift_weight_ratio * cost(post_lift_threshold_deg, post_lift_scale_deg))


class FirstTwoSteps(ManagerTermBase):
    """Pay once for unloading, then for two distinct directional and load-bearing landings."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.ends = torch.tensor(cfg.params['endpoints'], device=env.device)
        self.radii = torch.tensor(cfg.params['radii'], device=env.device)
        self.completed = torch.zeros(n, device=env.device, dtype=torch.long)
        self.best_unload = torch.zeros(n, device=env.device)
        self.best_lift = torch.zeros_like(self.best_unload)
        self.last_side = torch.full_like(self.completed, -1)
        self.air = torch.zeros((n, 2), device=env.device, dtype=torch.long)
        self.landed = torch.zeros_like(self.air)
        self.qualified = torch.zeros_like(self.air, dtype=torch.bool)
        self.origin = torch.zeros((n, 2, 2), device=env.device)
        self.pivot = torch.zeros_like(self.origin)
        self.rest_height = torch.zeros_like(self.air, dtype=torch.float)
        self.initial_share = torch.zeros_like(self.rest_height)
        self.direction = torch.zeros_like(self.best_unload[:, None].expand(n, 2))
        self.seen_tick = torch.full_like(self.completed, -1)
        self.max_pivot_motion = torch.zeros_like(self.rest_height)
        if "handoff_lift_m" in cfg.params:
            self.peak_lift = torch.zeros_like(self.rest_height)
            self.transfer_ticks = torch.zeros_like(self.air)
            self.direction_at_touch = torch.zeros_like(self.qualified)

        if "swing_target_s" in cfg.params:
            self.root_at_lift = torch.zeros_like(self.origin)
            self.stride_at_touch = torch.zeros_like(self.rest_height)
            self.com_bonus_at_lift = torch.zeros_like(self.rest_height)
        if "start_drift_free_m" in cfg.params:
            self.start_debit = torch.zeros_like(self.best_unload)
            self.debit_at_lift = torch.zeros_like(self.rest_height)
            self.age_at_lift = torch.zeros_like(self.rest_height)
        if "early_landing_bonus" in cfg.params:
            self.early_swing_credit = torch.zeros_like(self.rest_height)
            if not 0 < cfg.params["early_full_m"] < cfg.params["early_zero_m"]:
                raise ValueError("Invalid early forward swing credit window")
        if "com_boundary_m" in cfg.params:
            self.waiting_for_lift = torch.zeros(n, device=env.device, dtype=torch.bool)
            self.excess_charged = torch.zeros_like(self.best_unload)
        if "forward_swing_m" in cfg.params:
            self.onset_feet = torch.zeros_like(self.origin)
            self.initial_load = torch.zeros_like(self.rest_height)
            self.support_excursion = torch.zeros_like(self.rest_height)
        if "prelift_full_m" in cfg.params:
            self.previous_com = torch.zeros_like(self.direction)
            self.start_com = torch.zeros_like(self.direction)
            self.peak_advance = torch.zeros_like(self.best_unload)
            self.swing_credit = torch.zeros_like(self.rest_height)

    def __call__(self, env, asset_cfg, sensor_cfg, endpoints, radii, lift_bonus=0., target_lift_m=.015,
                 prelift_full_m=None, prelift_zero_m=None, forward_swing_m=None, com_boundary_m=None, com_scale=.30,
                 handoff_lift_m=None, swing_target_s=None, start_drift_free_m=None,
                 early_landing_bonus=None, early_full_m=None, early_zero_m=None):
        term = env.command_manager.get_term('base_velocity')
        minimum_forward = .025 if getattr(term, "directional_exchange", False) else .05
        age = (env.common_step_counter - term.start_tick) * env.step_dt
        new = (term.start_tick >= 0) & (self.seen_tick != term.start_tick)
        self.seen_tick.copy_(term.start_tick)
        self.completed = torch.where(new, 0, self.completed)
        self.last_side = torch.where(new, -1, self.last_side)
        self.best_unload.masked_fill_(new, 0.)
        self.completed.masked_fill_((relaxation(env) > 0.) | env.termination_manager.terminated, 2)
        active = (term.start_tick >= 0) & (age <= 2.5) & (self.completed < 2)
        if start_drift_free_m is not None:
            # Waiting out the old 2.5 s bonus window cannot cancel the first-step debit.
            active |= (term.start_tick >= 0) & (self.completed == 0) & near_forward(term.start_command, minimum_forward)
        if swing_target_s is not None:
            cancelled = near_forward(term.start_command, minimum_forward) & ~near_forward(term.vel_command_b, minimum_forward)
            self.completed.masked_fill_(cancelled, 2)
            active &= ~cancelled
        data = env.scene['robot'].data
        feet = data.body_link_pos_w[:, asset_cfg.body_ids]
        xy = feet[:, :, :2]
        up = torch.zeros_like(feet)
        up[..., 2] = 1
        up_body = quat_apply_inverse(data.body_link_quat_w[:, asset_cfg.body_ids], up)
        height = feet[..., 2] + ((self.ends * up_body.unsqueeze(-2)).sum(-1) - self.radii).amin(-1)
        force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0.)
        share = force / force.sum(1, keepdim=True).clamp_min(1.)
        self.initial_share = torch.where(new[:, None], share, self.initial_share)
        self.rest_height = torch.where(new[:, None], height, self.rest_height)
        yaw = data.heading_w
        cmd = getattr(term, "start_command", term.axis_command)
        if getattr(term, "directional_exchange", False) and forward_swing_m is not None:
            # The slower starts may take a shorter first step.
            slow = exchange_axis(cmd) == 1
            required_swing = (.15 * cmd[:, :1]).clamp(.005, forward_swing_m)
            forward_swing_m = torch.where(slow[:, None], required_swing, forward_swing_m)
        world = torch.stack((yaw.cos()*cmd[:, 0] - yaw.sin()*cmd[:, 1],
                             yaw.sin()*cmd[:, 0] + yaw.cos()*cmd[:, 1]), dim=1)
        self.direction = torch.where(new[:, None], torch.nn.functional.normalize(world, dim=1), self.direction)
        fade = torch.exp(-age.clamp_min(0.) / 1.5)
        unload = ((self.initial_share - share) / (self.initial_share - .20).clamp_min(.10)).clamp(0., 1.)

        pivot_xy = xy.flip([1])
        opposite_loaded = force.flip([1]) > 10.
        allowed = active[:, None] & (self.last_side[:, None] != torch.arange(2, device=env.device))
        free = (force < 5.) & opposite_loaded & allowed
        start = free & ((self.air == 0) | new[:, None])
        if swing_target_s is not None:
            root_xy = data.root_pos_w[:, None, :2]
            self.root_at_lift = torch.where(start[..., None], root_xy, self.root_at_lift)
        self.origin = torch.where(start[..., None], xy, self.origin)
        self.pivot = torch.where(start[..., None], pivot_xy, self.pivot)
        pivot_motion = (pivot_xy - self.pivot).norm(dim=-1)
        last_free = self.air > 0
        track_pivot = (free | last_free) if handoff_lift_m is not None else True
        self.max_pivot_motion = torch.where(start, 0., torch.maximum(self.max_pivot_motion, pivot_motion * track_pivot))
        self.air = torch.where(free, torch.where(start, 1, self.air+1), 0)
        support = opposite_loaded
        if handoff_lift_m is not None:
            # Freeze swing geometry on touchdown. The old support foot may then unload.
            self.transfer_ticks = torch.where(free, 0, (self.transfer_ticks + 1).clamp_max(6))
            receiving = (force >= 5.) & (force.sum(1, keepdim=True) >= 20.) & (self.transfer_ticks <= 5)
            support = free | receiving
            rise = (height - self.rest_height).clamp_min(0.)
            self.peak_lift = torch.where(start, rise, torch.where(free, torch.maximum(self.peak_lift, rise), self.peak_lift))
        self.qualified &= allowed & support & ~start & ~new[:, None]
        lifted = free & (self.air >= 2) & ((height-self.rest_height) >= .005)
        if prelift_full_m is not None:
            # Reward is computed before command resampling: the previous COM is the state
            # at command onset, before the first action under the new command.
            com = (data.body_com_pos_w[..., :2] * env._v14_mass_fractions).sum(dim=1)
            self.start_com = torch.where(new[:, None], self.previous_com, self.start_com)
            self.previous_com.copy_(com)
            advance = ((com - self.start_com) * self.direction).sum(1).clamp_min(0.)
            self.peak_advance = torch.maximum(torch.where(new, 0., self.peak_advance), advance)
            prelift_zero_m = getattr(env, "_v16_prelift_zero_m", prelift_zero_m)
            current_credit = ((prelift_zero_m - self.peak_advance) / (prelift_zero_m - prelift_full_m)).clamp(0., 1.)
            first_forward = active & (self.completed == 0) & near_forward(cmd, minimum_forward)
            if com_boundary_m is not None:
                self.waiting_for_lift = torch.where(new, first_forward, self.waiting_for_lift)
                self.waiting_for_lift &= first_forward & near_forward(term.vel_command_b, minimum_forward)
                self.excess_charged.masked_fill_(new, 0.)
                # Charge each new cm beyond the boundary even if a foot never lifts.
                # Award the positive side once on the verified lift, so waiting cannot earn it.
                signed = (com_boundary_m - self.peak_advance) / com_boundary_m
                excess = (-signed).clamp_min(0.)
                first_lift = self.waiting_for_lift & lifted.any(1)
                excess_gain = (excess - self.excess_charged).clamp_min(0.)
                com_event = com_scale * (signed.clamp_min(0.) * first_lift - excess_gain * self.waiting_for_lift)
                if swing_target_s is not None:
                    # Bank the positive COM bonus for this swing until the same foot accepts load.
                    self.com_bonus_at_lift = torch.where(lifted & ~self.qualified,
                        com_scale * signed[:, None].clamp(0., 1.), self.com_bonus_at_lift)
                    com_event = -com_scale * excess_gain * self.waiting_for_lift
                self.excess_charged = torch.where(self.waiting_for_lift, excess, self.excess_charged)
                self.waiting_for_lift &= ~first_lift
            # Freeze credit per swing at verified lift. A token early lift on one
            # foot cannot exempt a later swing of the other foot or a new swing.
            self.swing_credit = torch.where(lifted & ~self.qualified, current_credit[:, None], self.swing_credit)
            credit = torch.where(self.qualified | lifted, self.swing_credit, current_credit[:, None])
            credit = torch.where(first_forward[:, None], credit, 1.)
            if forward_swing_m is None:
                partial_lift = ((height - self.rest_height) / .005).clamp(0., 1.)
                prep = unload * partial_lift * free * credit
            else:
                self.initial_load = torch.where(new[:, None], force, self.initial_load)
                self.onset_feet = torch.where(new[:, None, None], xy, self.onset_feet)
                excursion = (xy - self.onset_feet).norm(dim=-1)
                self.support_excursion = torch.maximum(torch.where(new[:, None], 0., self.support_excursion), excursion)
                stable_support = opposite_loaded & (self.support_excursion.flip([1]) <= .015)
                # Require a real transfer: weight leaves one foot and is picked up by the other.
                delta = force - self.initial_load
                transfer = torch.minimum(-delta, delta.flip([1])).clamp_min(0.)
                target = (self.initial_load - .20 * self.initial_load.sum(1, keepdim=True)).clamp_min(10.)
                prep = torch.minimum(unload, (transfer / target).clamp_max(1.)) * stable_support * credit
            unload = torch.where(first_forward[:, None], prep, unload)
        unload = torch.where(active & (self.completed == 0) & (force.sum(1) > 20.), unload.amax(1), 0.)
        gain = (unload - self.best_unload).clamp_min(0.)
        self.best_unload = torch.maximum(self.best_unload, unload)
        if start_drift_free_m is not None:
            # These are cumulative return units. Charge only increases, once per onset.
            drift_cost = (.8 * ((self.peak_advance - start_drift_free_m).clamp_min(0.) / .04).square()).clamp_max(2.4)
            wait_cost = (age - .30).clamp(0., .80)
            potential = drift_cost + wait_cost
            fresh_lift = lifted & ~self.qualified
            self.debit_at_lift = torch.where(fresh_lift, potential[:, None], self.debit_at_lift)
            self.age_at_lift = torch.where(fresh_lift, age[:, None], self.age_at_lift)
            # Allow a real swing to finish. On a failed attempt charge the deferred excess;
            # a foot held in the air cannot indefinitely hide rising COM displacement.
            candidate = (lifted | self.qualified) & (self.max_pivot_motion <= .015)
            grace = candidate & ((age[:, None] - self.age_at_lift) <= .35)
            due = torch.where(grace, self.debit_at_lift, potential[:, None]).amin(1)
            self.start_debit.masked_fill_(new, 0.)
        self.qualified |= lifted
        contact = (force >= 5.) & (share >= .20) & self.qualified
        self.landed = torch.where(contact, self.landed+1, 0)
        radial0 = self.origin - self.pivot
        radial = xy - pivot_xy
        travel = ((radial - radial0) * self.direction[:, None]).sum(-1)
        cross = radial0[..., 0]*radial[..., 1] - radial0[..., 1]*radial[..., 0]
        arc = torch.atan2(cross, (radial0 * radial).sum(-1)) * cmd[:, 2:3].sign()
        min_travel = torch.where(slow[:, None], forward_swing_m, .015) if (
            getattr(term, "directional_exchange", False) and forward_swing_m is not None) else .015
        valid = torch.where(cmd[:, :2].norm(dim=1, keepdim=True) > .025, travel >= min_travel, arc >= math.radians(4.))
        if start_drift_free_m is not None:
            absolute = ((xy - self.origin) * self.direction[:, None]).sum(-1)
            body_relative = ((xy - self.origin - (root_xy - self.root_at_lift)) * self.direction[:, None]).sum(-1)
            minimum = (.05 * cmd[:, :1]).clamp(.005, .015)
            real_swing = torch.minimum(absolute, body_relative) >= minimum
            valid &= ~first_forward[:, None] | real_swing
        if early_landing_bonus is not None:
            # Credit belongs to this foot and swing. A lift without forward travel earns nothing.
            self.early_swing_credit.masked_fill_(new[:, None] | start, 0.)
            timely = ((early_zero_m - self.peak_advance) / (early_zero_m - early_full_m)).clamp(0., 1.)
            forward_travel = torch.minimum(travel, torch.minimum(absolute, body_relative))
            advanced = (free & self.qualified & first_forward[:, None] & (forward_travel >= forward_swing_m)
                        & (self.max_pivot_motion <= .015))
            self.early_swing_credit = torch.maximum(self.early_swing_credit, advanced * timely[:, None])
        if handoff_lift_m is not None:
            self.direction_at_touch = torch.where(last_free & ~free, valid, self.direction_at_touch)
            valid = self.direction_at_touch
        if swing_target_s is not None:
            advance = ((xy - self.origin - (root_xy - self.root_at_lift)) * self.direction[:, None]).sum(-1)
            target = swing_target_s * cmd[:, :1].clamp_min(.05)
            quality = (advance / target).clamp(0., 1.).square()
            self.stride_at_touch = torch.where(last_free & ~free, quality, self.stride_at_touch)
        landed = (self.landed == 2) & valid & (self.max_pivot_motion <= .015)
        if start_drift_free_m is not None:
            # At settlement use the receiving foot, even if the other foot is now lifting.
            landing_due = torch.where(grace, self.debit_at_lift, potential[:, None])
            due = torch.where(landed.any(1), (landed * landing_due).amax(1), due)
            # If a tentative swing ends without a valid step it loses the grace period.
            failed_touch = (self.landed == 2) & ~landed
            due = torch.where(failed_touch.any(1) & ~landed.any(1), potential, due)
            step_debit = (due - self.start_debit).clamp_min(0.) * first_forward
            self.start_debit += step_debit
        paid = landed.any(1)
        second = self.completed == 1
        self.qualified &= self.landed < 2
        self.last_side = torch.where(paid, landed.long().argmax(1), self.last_side)
        self.completed += paid.long()
        # Event values are in integrated return units; RewardManager multiplies by dt.
        landing_quality = paid.float()
        if handoff_lift_m is not None:
            height_fraction = (self.peak_lift / handoff_lift_m).clamp(0., 1.)
            landing_quality = ((.2 + .8 * height_fraction.square()) * landed).amax(1)
        if swing_target_s is not None:
            # A late catch can still earn some credit, but cannot earn the timely first-step bonus.
            timing = torch.where(first_forward[:, None], self.swing_credit, 1.)
            graded = (.2 + .8 * height_fraction.square()) * (.2 + .8 * self.stride_at_touch) * timing
            landing_quality = torch.where(near_forward(cmd, minimum_forward), (graded * landed).amax(1), landing_quality)
            com_event += (self.com_bonus_at_lift * landed * first_forward[:, None]).amax(1)
        reward = fade * (.08 * gain + landing_quality * torch.where(second, .45, .35))
        if early_landing_bonus is not None:
            # The existing landing test requires two loaded samples on the receiving foot.
            early_payment = early_landing_bonus * first_forward * (self.early_swing_credit * landed).amax(1)
            early_payment = torch.where(age <= 2.5, early_payment, 0.)
            reward += early_payment
        if com_boundary_m is not None:
            reward += com_event
        if lift_bonus:
            # Pay only for new height on a lightening foot with contralateral support.
            # Keep a single best value across both feet until a directional landing.
            self.best_lift.masked_fill_(new, 0.)
            light = ((.45 - share) / .35).clamp(0., 1.)
            lift = ((height - self.rest_height) / target_lift_m).clamp(0., 1.)
            progress = torch.where(allowed & opposite_loaded, light * lift, 0.)
            if prelift_full_m is not None:
                progress *= credit * (~first_forward[:, None] | free)
            if forward_swing_m is not None:
                # Replace the first forward lift bonus with progress toward the existing landing target.
                # Measure both absolute and relative travel so pivot drift cannot create progress.
                foot_travel = ((xy - self.origin) * self.direction[:, None]).sum(-1)
                swing = (torch.minimum(travel, foot_travel) / forward_swing_m).clamp(0., 1.)
                swing *= free & self.qualified & (self.max_pivot_motion <= .015) & stable_support
                if handoff_lift_m is not None:
                    # Vertical progress can precede forward motion. The opposite foot
                    # must support the body; only new progress earns the preparation bonus.
                    upright_lift = ((height - self.rest_height) / handoff_lift_m).clamp(0., 1.)
                    upright_lift *= free & (self.max_pivot_motion <= .015)
                    swing = .5 * (swing + upright_lift)
                progress = torch.where(first_forward[:, None], swing * credit, progress)
            progress = progress.amax(1)
            lift_gain = (progress - self.best_lift).clamp_min(0.)
            reward += fade * lift_bonus * lift_gain
            self.best_lift = torch.where(paid, 0., torch.maximum(self.best_lift, progress))
        if start_drift_free_m is not None:
            reward = torch.where(age <= 2.5, reward, 0.) - step_debit
        log = env.extras.get('log')
        if log is not None:
            if start_drift_free_m is not None:
                log['V16_start/forward_start_debit_per_tick'] = step_debit.mean()
            if early_landing_bonus is not None:
                log["V16_start/early_forward_landing_bonus_per_tick"] = early_payment.mean()
            log['V16_start/active_fraction'] = active.float().mean()
            log['V16_start/starts_per_tick'] = new.sum()
            log['V16_start/first_landings_per_tick'] = (paid & ~second).sum()
            log['V16_start/second_landings_per_tick'] = (paid & second).sum()
        return reward / env.step_dt
