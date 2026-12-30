"""Sampling-only arm of the paired V8 historical 76600 continuation."""
import torch
from isaaclab.envs.mdp import UniformVelocityCommand

DIRECTION_NAMES = ('forward', 'reverse', 'left', 'right', 'turn_left', 'turn_right')
COMMANDS = ((.5, 0., 0.), (-.3, 0., 0.), (0., .3, 0.), (0., -.3, 0.), (0., 0., 1.), (0., 0., -1.))
MOVING_FRACTION = .10
MOVING_THRESHOLD = .05


class BalancedCruiseCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.direction_index = torch.full_like(self.command_counter, -1)
        self.direction_commands = self.vel_command_b.new_tensor(COMMANDS)
        # New draws must not advance the native command/physics/PPO generators.
        self.direction_rng = torch.Generator(device=self.device).manual_seed(env.cfg.seed + 76600)
        for name in DIRECTION_NAMES:
            self.metrics[f'dedicated_{name}_seconds'] = torch.zeros_like(self.time_left)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        native = self.vel_command_b[env_ids]
        moving = ~self.is_standing_env[env_ids] & (native.norm(dim=1) >= MOVING_THRESHOLD)
        dedicated = moving & (torch.rand(len(env_ids), device=self.device, generator=self.direction_rng) < MOVING_FRACTION)
        direction = torch.randint(len(COMMANDS), (len(env_ids),), device=self.device, generator=self.direction_rng)
        self.vel_command_b[env_ids] = torch.where(dedicated[:, None], self.direction_commands[direction], native)
        self.direction_index[env_ids] = torch.where(dedicated, direction, -1)

    def _update_metrics(self):
        super()._update_metrics()
        for index, name in enumerate(DIRECTION_NAMES):
            self.metrics[f'dedicated_{name}_seconds'] += (self.direction_index == index) * self._env.step_dt


def configure(cfg, arm):
    """Only replace the sampler class in the balanced arm. Keep the original 10 s timer."""
    velocity = cfg.commands.base_velocity
    assert velocity.class_type is UniformVelocityCommand and not velocity.heading_command
    assert velocity.resampling_time_range == (10., 10.) and velocity.rel_standing_envs == .10
    for key, expected in zip(('lin_vel_x', 'lin_vel_y', 'ang_vel_z'), ((-.3,.5),(-.3,.3),(-1.,1.))):
        assert tuple(getattr(velocity.ranges, key)) == tuple(getattr(velocity.limit_ranges, key)) == expected
    if arm == 'balanced':
        velocity.class_type = BalancedCruiseCommand
    elif arm != 'control':
        raise ValueError(arm)
    return dict(arm=arm, native_standing_probability=velocity.rel_standing_envs,
                small_native_commands_preserved_below=MOVING_THRESHOLD, resampling_seconds=10.,
                moving_draw_replacement_probability=MOVING_FRACTION if arm=='balanced' else 0.,
                directions={name:list(cmd) for name,cmd in zip(DIRECTION_NAMES,COMMANDS)} if arm=='balanced' else {},
                eligible_at='every native command draw, including environment reset',
                duration_note='Native episode termination or timeout can shorten executed duration.')


def verify_sampling(env, arm):
    term = env.command_manager.get_term('base_velocity')
    expected = BalancedCruiseCommand if arm == 'balanced' else UniformVelocityCommand
    assert type(term) is expected
    snapshot = dict(arm=arm, sampler=type(term).__name__, environments=env.num_envs,
                    native_standing_draws=int(term.is_standing_env.sum()), timer_s=term.cfg.resampling_time_range)
    if arm == 'balanced':
        dedicated = term.direction_index >= 0
        assert not (term.is_standing_env & dedicated).any()
        torch.testing.assert_close(term.command[dedicated], term.direction_commands[term.direction_index[dedicated]])
        counts = torch.bincount(term.direction_index[dedicated], minlength=len(COMMANDS))
        if env.num_envs >= 2048:
            assert (counts > 0).all()
        snapshot['dedicated_draws_by_direction'] = dict(zip(DIRECTION_NAMES, counts.tolist()))
        snapshot['native_draws'] = int((~dedicated).sum())
    return snapshot
