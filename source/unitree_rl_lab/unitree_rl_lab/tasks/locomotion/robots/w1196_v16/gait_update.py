"""Phase-free low-speed gait rewards on the flat W1196 terrain."""
import math
import torch
from isaaclab.envs.mdp import action_rate_l2, joint_vel_l2
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from .standing import quiet_weight
from .two_step import near_forward, exchange_axis
from ..w1196_v14.disturbances import recovery_end, relaxation


def quiet_measured_pose(env, width_deg, stop_buffer_s, ramp_s, speed_scale_rad_s, speed_weight):
    data = env.scene['robot'].data
    mse = (data.joint_pos - data.default_joint_pos).square().mean(dim=1)
    speed_sq = data.joint_vel.square().mean(dim=1)
    pose_score = 1. / (1. + mse / math.radians(width_deg)**2)
    motion_cost = speed_sq / (speed_sq + speed_scale_rad_s**2)
    return quiet_weight(env, stop_buffer_s, ramp_s) * (pose_score - speed_weight * motion_cost)


def quiet_joint_velocity(env, stop_buffer_s, ramp_s):
    term = env.command_manager.get_term("base_velocity")
    settled = ((term.standing_age() - stop_buffer_s) / ramp_s).clamp(0., 1.)
    quiet = term.is_standing_env & (term.command == 0.).all(dim=1)
    recovered = env.episode_length_buf >= recovery_end(env)
    return joint_vel_l2(env) * settled * quiet * recovered


def quiet_action_rate(env, stop_buffer_s, ramp_s):
    """Apply extra smoothing to adjacent policy actions in settled zero-command stance."""
    return action_rate_l2(env) * quiet_weight(env, stop_buffer_s, ramp_s)


def forward_unload_fraction(env, sensor_cfg):
    load = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0.)
    total = load.sum(dim=1, keepdim=True)
    fraction = load / total.clamp_min(1.)
    unload = ((.45 - fraction) / (.45 - .10)).clamp(0., 1.)
    supported = (load.flip([1]) > 10.) & (total > 20.)
    forward = near_forward(env.command_manager.get_command("base_velocity"))
    return unload * supported * forward[:, None]


def forward_swing_joint_velocity(env, asset_cfg, sensor_cfg, swing_scale):
    """Keep the global speed cost, discounting only the unloading hip pitch and knee."""
    velocities_sq = env.scene[asset_cfg.name].data.joint_vel.square()
    selected = velocities_sq[:, asset_cfg.joint_ids].reshape(-1, 2, 2).sum(-1)
    unload = forward_unload_fraction(env, sensor_cfg)
    recovered = env.episode_length_buf >= recovery_end(env)
    discount = (1. - swing_scale) * (selected * unload).sum(-1) * recovered
    return velocities_sq.sum(-1) - discount


def forward_swing_joint_deviation(env, asset_cfg, sensor_cfg, swing_scale):
    """Joint order per foot is hip pitch, knee, ankle pitch, ankle roll; force order matches."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    deviation = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids]).abs().reshape(-1, 2, 4)
    scale = 1. - (1. - swing_scale) * forward_unload_fraction(env, sensor_cfg)
    return (deviation[:, :, :2].sum(-1) * scale + deviation[:, :, 2:].sum(-1)).sum(-1)


class QuietTargetChange(ManagerTermBase):
    """Penalize the two most rapidly changing joint targets only in settled, undisturbed stance."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros_like(env.scene["robot"].data.joint_pos_target)
        self.was_quiet = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.was_quiet[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, stop_buffer_s, ramp_s, deadband_deg, scale_deg):
        term = env.command_manager.get_term("base_velocity")
        age = term.standing_age()
        quiet = (term.is_standing_env & (term.command == 0.).all(dim=1)
                 & (age >= stop_buffer_s) & (env.episode_length_buf >= recovery_end(env)))
        target = env.scene["robot"].data.joint_pos_target
        delta = (target - self.previous).abs()
        largest = delta.topk(2, dim=1, sorted=False).values
        cost = (largest - math.radians(deadband_deg)).clamp_min(0.).mean(dim=1) / math.radians(scale_deg)
        ramp = ((age - stop_buffer_s) / ramp_s).clamp(0., 1.)
        result = cost * (quiet & self.was_quiet) * ramp
        self.previous.copy_(target)
        self.was_quiet.copy_(quiet)
        return result


class LoadedSoleSlip(ManagerTermBase):
    """Speed at a representative point of the loaded sole on flat terrain.

    Estimate its location from the lowest collision-capsule ends. Use the
    material velocity at that point, not the velocity of a moving footprint.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ends = torch.as_tensor(cfg.params['endpoints'], device=env.device)
        self.radii = torch.as_tensor(cfg.params['radii'], device=env.device)

    def __call__(self, env, asset_cfg, sensor_cfg, endpoints, radii, contact_band_m, deadband_m_s):
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.body_ids
        quat = data.body_link_quat_w[:, ids]
        up = torch.zeros_like(quat[..., :3])
        up[..., 2] = 1.
        local_up = quat_apply_inverse(quat, up)
        height = (self.ends * local_up.unsqueeze(-2)).sum(-1) - self.radii
        near = (1. - (height - height.amin(-1, keepdim=True)) / contact_band_m).clamp_min(0.)
        near = near / near.sum(-1, keepdim=True)
        local_center = (self.ends * near.unsqueeze(-1)).sum(-2)
        radius = (self.radii * near).sum(-1, keepdim=True)
        offset = quat_apply(quat, local_center) - radius * up
        velocity = data.body_link_lin_vel_w[:, ids] + torch.cross(data.body_link_ang_vel_w[:, ids], offset, dim=-1)
        load = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0.)
        # Normalize by total support load. Fade continuously when both feet unload.
        weights = load / load.sum(1, keepdim=True).clamp_min(10.)
        return (weights * (velocity[..., :2].norm(dim=-1) - deadband_m_s).clamp_min(0.)).sum(1)


class SupportedSwingClearance(ManagerTermBase):
    """Reward a raised sole moving in the commanded direction while the other leg supports the body."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ends = torch.as_tensor(cfg.params["endpoints"], device=env.device)
        self.radii = torch.as_tensor(cfg.params["radii"], device=env.device)

    def __call__(self, env, asset_cfg, sensor_cfg, endpoints, radii, target_m, exchange_air_limit_s=None):
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.body_ids
        quat = data.body_link_quat_w[:, ids]
        up = torch.zeros_like(quat[..., :3])
        up[..., 2] = 1.
        local_up = quat_apply_inverse(quat, up)
        height = data.body_link_pos_w[:, ids, 2] + (
            (self.ends * local_up.unsqueeze(-2)).sum(-1) - self.radii).amin(-1)
        clearance = ((height - height.flip([1])) / target_m).clamp(0., 1.)

        cmd = env.command_manager.get_command("base_velocity")
        yaw = data.heading_w
        vx, vy, turn = cmd.unbind(1)
        translation = torch.stack((yaw.cos()*vx - yaw.sin()*vy, yaw.sin()*vx + yaw.cos()*vy), 1)
        arm = data.body_link_pos_w[:, ids, :2] - data.root_pos_w[:, None, :2]
        tangent = torch.stack((-arm[..., 1], arm[..., 0]), dim=-1)
        desired = translation[:, None] + turn[:, None, None] * tangent
        velocity = data.body_link_lin_vel_w[:, ids, :2]
        speed = desired.norm(dim=-1).clamp_min(.03)
        direction = desired / speed.unsqueeze(-1)
        absolute = (velocity * direction).sum(-1)
        relative = ((velocity - velocity.flip([1])) * direction).sum(-1)
        moving = (torch.minimum(absolute, relative) / speed).clamp(0., 1.)
        force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
        supported = (force < 5.) & (force.flip([1]) > 10.)
        undisturbed = env.episode_length_buf >= recovery_end(env)
        if exchange_air_limit_s is not None:
            air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
            supported &= (exchange_axis(cmd) == 0)[:, None] | (air <= exchange_air_limit_s)
        return (supported * clearance * moving).amax(1) * undisturbed


class MeasuredStepTiming(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from .step_timing import ContactTiming
        self.timers = ContactTiming(env.num_envs, env.device, env.step_dt)

    def reset(self, env_ids=None):
        self.timers.reset(slice(None) if env_ids is None else env_ids)

    def __call__(self, env, sensor_cfg, threshold, command_fraction, stance_s, swing_s,
                 band_s, shoulder_s, contact_n):
        from .standing import biped_air_time, relaxation
        cmd = env.command_manager.get_command('base_velocity')
        ranges = env.cfg.commands.base_velocity.ranges
        vx = cmd[:, 0] / torch.where(cmd[:, 0] < 0, abs(ranges.lin_vel_x[0]), ranges.lin_vel_x[1])
        vy = cmd[:, 1] / ranges.lin_vel_y[1]
        translating = vx.square() + vy.square() > command_fraction**2
        recovered = relaxation(env) <= 0.
        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
        timing = self.timers.step(forces > contact_n, translating & recovered,
                                  stance_s, swing_s, band_s, shoulder_s)
        turning = cmd[:, 2].abs() > command_fraction * ranges.ang_vel_z[1]
        legacy = biped_air_time(env, sensor_cfg, threshold, command_fraction)
        return timing + legacy * (~translating & turning & recovered)


class ForwardStrideLanding(ManagerTermBase):
    """Pay for pelvis-relative swing only after a stable, alternating support exchange."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.params.get("timing_target_s") is not None:
            if not (0 <= cfg.params["timing_min_s"] < cfg.params["timing_target_s"]
                    <= cfg.params["timing_plateau_s"] < cfg.params["max_swing_s"]):
                raise ValueError("Invalid landing timing window")
        self.ends = torch.as_tensor(cfg.params["endpoints"], device=env.device)
        self.radii = torch.as_tensor(cfg.params["radii"], device=env.device)
        pair = (env.num_envs, 2)
        self.was_loaded = torch.zeros(pair, dtype=torch.bool, device=env.device)
        self.in_swing = torch.zeros_like(self.was_loaded)
        self.swing_ticks = torch.zeros_like(self.was_loaded, dtype=torch.long)
        self.lifted = torch.zeros_like(self.was_loaded)
        self.pivot = torch.zeros((*pair, 2), device=env.device)
        self.swing_origin = torch.zeros_like(self.pivot)
        self.relative_origin = torch.zeros_like(self.pivot)
        self.direction = torch.zeros_like(self.pivot)
        self.target = torch.ones(pair, device=env.device)
        self.accept_window = torch.zeros_like(self.swing_ticks)
        self.load_ticks = torch.zeros_like(self.swing_ticks)
        self.banked = torch.zeros_like(self.target)
        self.last_side = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        if cfg.params.get("axis_exchange"):
            self.last_axis = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
            self.unsupported_ticks = torch.zeros_like(self.swing_ticks)
        self.sides = torch.arange(2, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        if hasattr(self, "last_axis"):
            self.last_axis[ids] = 0
            self.unsupported_ticks[ids] = 0
        self.was_loaded[ids] = False
        self.in_swing[ids] = False
        self.accept_window[ids] = 0
        self.load_ticks[ids] = 0
        self.last_side[ids] = -1

    def __call__(self, env, asset_cfg, sensor_cfg, endpoints, radii, swing_target_s, max_swing_s,
                 timing_min_s=None, timing_target_s=None, timing_plateau_s=None, axis_exchange=False):
        term = env.command_manager.get_term('base_velocity')
        cmd = term.vel_command_b
        age = (env.common_step_counter - term.start_tick) * env.step_dt
        enabled = near_forward(cmd) & (relaxation(env) <= 0.) & ~env.termination_manager.terminated
        if axis_exchange:
            axis = exchange_axis(cmd)
            enabled = (axis != 0) & (relaxation(env) <= 0.) & ~env.termination_manager.terminated
            changed = axis != self.last_axis
            self.last_side.masked_fill_(changed, -1)
            self.in_swing &= ~changed[:, None]
            self.accept_window.masked_fill_(changed[:, None], 0)
            self.load_ticks.masked_fill_(changed[:, None], 0)
            self.last_axis.copy_(axis)
        elif getattr(term, "directional_exchange", False):
            enabled &= exchange_axis(cmd) == 0
        if timing_target_s is None:
            # The two-step reward handles spatial progress at startup.
            enabled = enabled & (age > 2.5)
        self.last_side.masked_fill_(~enabled, -1)
        allowed = enabled[:, None] & (self.last_side[:, None] != self.sides)
        data = env.scene[asset_cfg.name].data
        feet = data.body_link_pos_w[:, asset_cfg.body_ids]
        xy = feet[..., :2]
        relative = xy - data.root_pos_w[:, None, :2]
        force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0.)
        loaded = force >= 5.
        free = ~loaded & (force.flip([1]) > 10.) & allowed
        begin = free & self.was_loaded
        self.pivot = torch.where(begin[..., None], xy.flip([1]), self.pivot)
        self.swing_origin = torch.where(begin[..., None], xy, self.swing_origin)
        self.relative_origin = torch.where(begin[..., None], relative, self.relative_origin)
        yaw = data.heading_w
        heading = torch.stack((yaw.cos(), yaw.sin()), dim=1)
        if axis_exchange:
            lateral = torch.stack((-yaw.sin(), yaw.cos()), dim=1)
            heading = torch.where((axis.abs() == 2)[:, None], lateral, heading) * axis.sign()[:, None]
        self.direction = torch.where(begin[..., None], heading[:, None], self.direction)
        self.target = torch.where(begin, swing_target_s * cmd[:, :1].clamp_min(.05), self.target)
        if axis_exchange:
            speed = torch.where(axis.abs() == 3, cmd[:, 2].abs(), cmd[:, :2].norm(dim=1))
            self.target = torch.where(begin, (swing_target_s * speed[:, None]).clamp_min(.005), self.target)
        pivot_ok = (xy.flip([1]) - self.pivot).square().sum(-1) <= .015**2
        swinging = (self.in_swing | begin) & free & pivot_ok
        self.swing_ticks = torch.where(begin, 1, self.swing_ticks + swinging.long())
        up = torch.zeros_like(feet)
        up[..., 2] = 1.
        local_up = quat_apply_inverse(data.body_link_quat_w[:, asset_cfg.body_ids], up)
        sole = feet[..., 2] + ((self.ends * local_up.unsqueeze(-2)).sum(-1) - self.radii).amin(-1)
        raised = (sole - sole.flip([1])) >= .005
        self.lifted = (self.lifted & ~begin) | (swinging & raised)
        touch = self.in_swing & loaded & allowed & pivot_ok & self.lifted & (self.swing_ticks >= 2)
        advance = ((relative - self.relative_origin) * self.direction).sum(-1)
        foot_motion = xy - self.swing_origin
        ground_advance = (foot_motion * self.direction).sum(-1)
        support_advance = ((foot_motion - (xy.flip([1]) - self.pivot)) * self.direction).sum(-1)
        # Retracting the pelvis above a stationary toe must not count as a forward step.
        advance = torch.minimum(advance, torch.minimum(ground_advance, support_advance))
        if axis_exchange:
            # Turn angle about the planted foot in world coordinates, signed by yaw command.
            initial = self.swing_origin - self.pivot
            current = xy - xy.flip([1])
            cross = initial[..., 0]*current[..., 1] - initial[..., 1]*current[..., 0]
            angle = torch.atan2(cross, (initial*current).sum(-1)) * axis.sign()[:, None]
            advance = torch.where((axis.abs() == 3)[:, None], angle, advance)
        grade = (advance / self.target).clamp(0., 1.).square()
        # Integrate only actual swing time. Splitting a swing into small steps buys no extra airtime.
        duration = (env.step_dt * self.swing_ticks).clamp_max(max_swing_s)
        credit = grade * duration
        if timing_target_s is not None:
            # Pay continuous single support once, when the forward-moving foot takes weight.
            minimum_advance = (.20 * self.target).clamp_min(.005)
            if axis_exchange:
                minimum_advance = torch.where((axis.abs() == 3)[:, None],
                    (.25*self.target).clamp_min(math.radians(1.)), minimum_advance)
            touch = touch & (advance >= minimum_advance)
            rising = ((duration - timing_min_s) / (timing_target_s - timing_min_s)).clamp(0., 1.)
            falling = ((max_swing_s - duration) / (max_swing_s - timing_plateau_s)).clamp(0., 1.)
            credit = duration.clamp_max(timing_target_s) * rising.square() * falling
            if axis_exchange:
                credit = credit * (.35 + .65*(advance/self.target).clamp(0., 1.))
        self.banked = torch.where(touch, credit, self.banked)
        total_load = force.sum(1, keepdim=True)
        receiving = loaded & allowed & (total_load >= 20.)
        self.accept_window = torch.where(touch, 5, (self.accept_window - 1).clamp_min(0)) * receiving
        bearing = (self.accept_window > 0) & (force >= .20 * total_load)
        self.load_ticks = torch.where(bearing, self.load_ticks + 1, 0)
        paid = self.load_ticks == 2
        self.accept_window.masked_fill_(paid, 0)
        self.last_side = torch.where(paid.any(1), paid.long().argmax(1), self.last_side)
        self.was_loaded = loaded & enabled[:, None]
        if timing_target_s is not None:
            self.was_loaded |= loaded.all(dim=1, keepdim=True)
        self.in_swing = swinging
        reward = (self.banked * paid).amax(1) / env.step_dt
        if axis_exchange:
            # A held foot cannot keep earning airtime. Penalize prolonged single support even
            # when the foot is not the next eligible receiver or the support foot is sliding.
            self.unsupported_ticks = torch.where(~loaded & (force.flip([1]) > 10.) & enabled[:, None],
                torch.where(changed[:, None], 1, self.unsupported_ticks + 1), 0)
            elapsed = self.unsupported_ticks.amax(1) * env.step_dt
            overlong = ((elapsed - .45) / .30).clamp(0., 1.)
            lateral_dir = torch.stack((-yaw.sin(), yaw.cos()), dim=1)
            width = ((xy[:, 1] - xy[:, 0]) * lateral_dir).sum(1)
            narrow = ((.20 - width) / .10).clamp(0., 2.).square()
            roll = data.projected_gravity_b[:, 1].abs().clamp_max(1.).asin()
            lean = ((roll - math.radians(7)) / math.radians(8)).clamp(0., 2.).square()
            yaw_error = (data.root_ang_vel_w[:, 2] - cmd[:, 2]).abs()
            unwanted_turn = ((yaw_error - .1) / .4).clamp(0., 2.).square()
            reward -= enabled * (.5*overlong + (axis.abs() == 2)*(.35*lean + .5*narrow)
                                 + (axis.abs() != 3)*.2*unwanted_turn)
        return reward
