"""Dedicated long forward commands and a gait-cycle mean speed objective for flat V8."""
import math

import torch
from isaaclab.managers import RewardTermCfg
from w1196_v8 import six_stop


class ForwardCruiseCommand(six_stop.SixDirectionLongCruiseCommand):
    fraction_at_reset = .30
    full_speed_probability = 2 / 3
    duration_s = (10., 15.)
    velocity_range = (.30, .50)
    warmup_s = 1.2

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cruising = torch.zeros_like(self.scripted)
        self.forward_ticks = torch.zeros_like(self.command_counter)
        self.previous_vx = torch.zeros_like(self.time_left)
        cycle = env.cfg.gait.period / env.step_dt
        assert math.isclose(cycle, round(cycle), abs_tol=1.e-5)
        self.cycle_steps = round(cycle)
        self.warmup_steps = round(self.warmup_s / env.step_dt)
        assert self.warmup_steps >= self.cycle_steps
        self.vx_history = self.time_left.new_zeros((self.cycle_steps, env.num_envs))
        for name in ('cruise_seconds', 'full_speed_cruise_seconds', 'six_direction_seconds',
                     'native_seconds', 'forward_deficit_eligible_seconds'):
            self.metrics[name] = torch.zeros_like(self.time_left)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # CommandTerm clears command_counter at episode reset and increments it AFTER this callback.
        draws = torch.rand(len(env_ids), 4, device=self.device)
        fresh = self.command_counter[env_ids] == 0
        dedicated = fresh & ~self.scripted[env_ids] & (draws[:, 0] < self.fraction_at_reset / .70)
        self.cruising[env_ids] = dedicated
        duration = self.duration_s[0] + (self.duration_s[1] - self.duration_s[0]) * draws[:, 1]
        # CommandTerm has already assigned the regular 10 s timer. Override it for dedicated runs.
        self.time_left[env_ids] = torch.where(dedicated, duration, self.time_left[env_ids])
        lo, hi = self.velocity_range
        velocity = torch.where(draws[:, 2] < self.full_speed_probability, hi, lo + (hi - lo) * draws[:, 3])
        forward = torch.zeros_like(self.vel_command_b[env_ids])
        forward[:, 0] = velocity
        self.vel_command_b[env_ids] = torch.where(dedicated[:, None], forward, self.vel_command_b[env_ids])
        self.is_standing_env[env_ids] &= ~dedicated
        self.forward_ticks[env_ids] = 0
        self.previous_vx[env_ids] = 0.

    def cycle_speed_cost(self, measured_vx, step, target_fraction, error_scale):
        # RewardManager calls this once per control step, before resetting or changing commands.
        vx, vy, wz = self.command.unbind(dim=1)
        pure = (vx >= self.velocity_range[0]) & (vy.abs() <= 1.e-5) & (wz.abs() <= 1.e-5)
        same_speed = (vx - self.previous_vx).abs() <= 1.e-5
        self.forward_ticks[:] = torch.where(pure, torch.where(same_speed, self.forward_ticks + 1, 1), 0)
        self.previous_vx.copy_(vx)
        self.vx_history[step % self.cycle_steps].copy_(measured_vx)
        eligible = self.forward_ticks >= self.warmup_steps
        dt = self._env.step_dt
        # Count the mode that actually generated this step, including the last step before a reset.
        self.metrics['cruise_seconds'] += self.cruising * dt
        self.metrics['full_speed_cruise_seconds'] += (self.cruising & (vx == self.velocity_range[1])) * dt
        self.metrics['six_direction_seconds'] += self.scripted * dt
        self.metrics['native_seconds'] += (~self.cruising & ~self.scripted) * dt
        self.metrics['forward_deficit_eligible_seconds'] += eligible * dt
        return eligible * (target_fraction * vx - self.vx_history.mean(dim=0)).clamp_min(0.) / error_scale


def forward_cycle_underspeed(env, target_fraction, error_scale):
    term = env.command_manager.get_term('base_velocity')
    return term.cycle_speed_cost(env.scene['robot'].data.root_lin_vel_b[:, 0],
                                 env.common_step_counter, target_fraction, error_scale)


def initialize_episode_ages(env):
    """Apply RSL's initial randomization to non-cruise envs while giving cruises their full horizon."""
    term = env.command_manager.get_term('base_velocity')
    ages = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
    env.episode_length_buf.copy_(torch.where(term.cruising, 0, ages))
    assert (env.episode_length_buf[term.cruising] == 0).all()


def configure(cfg, contract):
    assert cfg.episode_length_s >= ForwardCruiseCommand.duration_s[1]
    assert cfg.commands.base_velocity.resampling_time_range == (10., 10.)
    assert contract['scripted_fraction'] == .30 and contract.pop('native_fraction') == .70
    cfg.commands.base_velocity.class_type = ForwardCruiseCommand
    cfg.rewards.forward_cycle_underspeed = RewardTermCfg(
        func=forward_cycle_underspeed, weight=-.25, params=dict(target_fraction=.90, error_scale=.10))
    contract.update(
        reset_mode_probabilities=dict(dedicated_forward=.30, six_direction=.30, native=.40),
        subsequent_mode_probabilities=dict(dedicated_forward=0., six_direction=.30, native=.70),
        dedicated_forward_duration_s=ForwardCruiseCommand.duration_s,
        dedicated_forward_velocity_mps=ForwardCruiseCommand.velocity_range,
        dedicated_exact_max_speed_fraction=ForwardCruiseCommand.full_speed_probability,
        initial_episode_age='zero for dedicated forward, original RSL uniform random for other envs',
        forward_underspeed=dict(weight=-.25, target_fraction=.90, error_scale_mps=.10,
            constant_command_warmup_s=ForwardCruiseCommand.warmup_s, mean_window_s=cfg.gait.period,
            velocity_frame='instantaneous body-frame vx averaged over the last complete gait period',
            eligibility='all modes with constant vx >= 0.3 m/s and abs(vy), abs(wz) <= 1e-5',
            timer_reset='command resampling, episode reset, velocity change or exit from pure forward'))


def verify(env, export, contract):
    result = six_stop.verify(env, export, contract)
    term = env.command_manager.get_term('base_velocity')
    assert isinstance(term, ForwardCruiseCommand)
    reward = env.reward_manager.get_term_cfg('forward_cycle_underspeed')
    assert reward.weight == -.25 and reward.params == dict(target_fraction=.90, error_scale=.10)
    assert not (term.scripted & term.cruising).any()
    values = term.command[term.cruising]
    durations = term.time_left[term.cruising]
    assert not term.is_standing_env[term.cruising].any()
    assert (values[:, 1:] == 0.).all()
    lo, hi = term.velocity_range
    assert ((values[:, 0] >= lo) & (values[:, 0] <= hi)).all()
    assert ((durations >= term.duration_s[0]) & (durations <= term.duration_s[1])).all()
    assert (term.time_left[~term.cruising] == 10.).all()
    n_cruise = len(values)
    n_full = (values[:, 0] == hi).sum().item()
    if env.num_envs >= 1024:
        assert n_cruise > 0 and 0 < n_full < n_cruise and (~term.scripted & ~term.cruising).any()
    return dict(**result, dedicated_count=n_cruise, dedicated_full_speed_count=n_full,
                sampled_dedicated_s=[durations.min().item(), durations.max().item()] if n_cruise else [],
                cycle_steps=term.cycle_steps, warmup_steps=term.warmup_steps,
                six_direction_count=term.scripted.sum().item(),
                native_count=(~term.scripted & ~term.cruising).sum().item())
