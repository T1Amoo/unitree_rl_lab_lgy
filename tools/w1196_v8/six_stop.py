"""Balanced stop-and-restart samples for sagittal, lateral, and turning commands."""
import math
import torch
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.managers import RewardTermCfg
from w1196_v8 import straight_stop


class SixDirectionStopCommand(straight_stop.StraightStopCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.script_velocity = torch.zeros_like(self.vel_command_b)
        self.last_moving = torch.zeros_like(self.vel_command_b)
        self.directions = self.vel_command_b.new_tensor([
            [.5, 0, 0], [-.3, 0, 0], [0, .3, 0], [0, -.3, 0], [0, 0, 1.], [0, 0, -1.]])

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        n = len(env_ids)
        direction = torch.randint(6, (n,), device=self.device)
        u = torch.rand(n, 2, device=self.device)
        factor = torch.where(u[:, 0] < .5, 1., .33 + .67*u[:, 1])
        self.script_velocity[env_ids] = self.directions[direction] * factor[:, None]

    def _update_command(self):
        UniformVelocityCommand._update_command(self)
        age = self.cfg.resampling_time_range[1] - self.time_left
        moving = ((age >= self.start) & (age < self.release)) | (age >= self.restart)
        self.vel_command_b[:] = torch.where(self.scripted[:, None],
            self.script_velocity * moving[:, None], self.vel_command_b)
        self.is_standing_env[:] = torch.where(self.scripted, ~moving, self.is_standing_env)


class SixDirectionLongCruiseCommand(SixDirectionStopCommand):
    """Use the original long-duration draw for every first scripted move."""
    short_given_script = 0.


def brake_axis_cost(env):
    state = straight_stop.transition(env)
    term = env.command_manager.get_term('base_velocity')
    cmd = term.command
    term.last_moving[:] = torch.where(state['moving'][:, None], cmd, term.last_moving)
    brake = (~state['moving']) & (state['stop_age'] <= 2.) & (env.episode_length_buf > 1)
    data = env.scene['robot'].data
    rate = data.root_ang_vel_b.abs()
    # Pitch/roll stay free below the tilt threshold. A turn may finish rotating at release.
    tilt = (data.projected_gravity_b[:, :2].abs() - math.sin(math.radians(5.))).clamp_min(0.)
    planar = (tilt / .10).square() + ((rate[:, [1,0]] - .6).clamp_min(0.) / 1.2).square()
    yaw = ((rate[:, 2] - .10).clamp_min(0.) / .6).square()
    yaw *= ((state['stop_age']-.10)/.40).clamp(0.,1.)
    weights = term.last_moving.abs() / cmd.new_tensor([.5,.3,1.])
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.e-6)
    return brake * (weights * torch.cat((planar, yaw[:, None]), dim=1).clamp(max=2.)).sum(dim=1)


def configure(cfg, contract, *, long_cruise=False):
    command_class = SixDirectionLongCruiseCommand if long_cruise else SixDirectionStopCommand
    cfg.commands.base_velocity.class_type = command_class
    cfg.rewards.directional_braking = RewardTermCfg(func=brake_axis_cost, weight=-.30)
    contract.pop('forward_given_script')
    contract.update(script_directions=['forward','reverse','left','right','yaw_left','yaw_right'],
                    direction_probability_given_script=1/6, directional_braking_weight=-.30,
                    full_speed_given_direction=.50, lower_random_speed_fraction=.33,
                    stop_reward_axes=['pitch','roll','yaw rate'])
    if long_cruise:
        contract.update(short_given_script=command_class.short_given_script,
                        first_scripted_movement_s=[3.0, 4.5])


def verify(env, export, contract):
    result = straight_stop.verify(env, export, contract)
    term = env.command_manager.get_term('base_velocity')
    vectors = term.script_velocity[term.scripted]
    counts = [(vectors @ direction > 0).sum().item() for direction in term.directions]
    if env.num_envs >= 1024:
        assert min(counts) > 0 and ((vectors != 0).sum(dim=1)==1).all(), counts
    assert isinstance(term, SixDirectionStopCommand)
    assert env.reward_manager.get_term_cfg('directional_braking').weight == -.30
    assert term.short_given_script == contract['short_given_script']
    if isinstance(term, SixDirectionLongCruiseCommand):
        duration = (term.release - term.start)[term.scripted]
        lo, hi = contract['first_scripted_movement_s']
        assert ((duration >= lo-1.e-5) & (duration <= hi+1.e-5)).all()
        if duration.numel():
            result['sampled_first_movement_s'] = [duration.min().item(), duration.max().item()]
    return dict(**result, sampled_direction_counts=counts, directions=contract['script_directions'])
