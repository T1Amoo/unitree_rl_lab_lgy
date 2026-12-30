"""V14 command sampling with a standing-frame allocation independent of episode survival."""
import torch
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.utils.math import wrap_to_pi


class FrameBalancedVelocityCommand(UniformVelocityCommand):
    """Give every environment a staggered standing window on the shared simulation clock."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        duration, longest = cfg.resampling_time_range
        if duration != longest or duration <= 0 or not 0 <= cfg.rel_standing_envs <= 1:
            raise ValueError("V14 requires a fixed positive command duration and a standing fraction in [0, 1]")
        self.standing_steps = round(duration / env.step_dt) if cfg.rel_standing_envs else 0
        self.cycle_steps = max(1, round(self.standing_steps / cfg.rel_standing_envs)) if cfg.rel_standing_envs else 1
        # Equally spaced phases guarantee the fraction on each tick. The permutation
        # prevents the standing slots from corresponding to a particular row of the terrain.
        ranks = torch.randperm(self.num_envs, device=self.device)
        self.phase_offset = ranks * self.cycle_steps // self.num_envs

    def _standing_slots(self, env_ids):
        return (self.phase_offset[env_ids] + self._env.common_step_counter) % self.cycle_steps < self.standing_steps

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        standing = self._standing_slots(env_ids)
        self.is_standing_env[env_ids] = standing
        if self.cfg.heading_command:
            # Reset observations are built before the first parent update. Supply its yaw command immediately.
            error = wrap_to_pi(self.heading_target[env_ids] - self.robot.data.heading_w[env_ids])
            correction = (self.cfg.heading_control_stiffness * error).clamp(*self.cfg.ranges.ang_vel_z)
            yaw = self.vel_command_b[env_ids, 2]
            self.vel_command_b[env_ids, 2] = torch.where(self.is_heading_env[env_ids], correction, yaw)
        # Explicit env.reset() returns its observation before the first _update_command().
        self.vel_command_b[env_ids] = self.vel_command_b[env_ids].masked_fill(standing[:, None], 0.)

    def _update_command(self):
        standing = self._standing_slots(slice(None))
        # On release draw a fresh walking command with the full V8 holding time.
        leaving_stand = (self.is_standing_env & ~standing).nonzero().flatten()
        self._resample(leaving_stand)
        self.is_standing_env.copy_(standing)
        super()._update_command()
        logs = self._env.extras.get("log")
        if logs is not None:
            logs["V14_sampling/zero_command_frame_fraction"] = (self.command == 0.).all(dim=1).float().mean()
