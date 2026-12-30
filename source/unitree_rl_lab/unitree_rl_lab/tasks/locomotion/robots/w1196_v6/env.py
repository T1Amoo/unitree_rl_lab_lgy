"""Randomize command latency through the unmodified official PACE public API."""
import torch

from ..w1196_v5.env import W1196V5Env
from .delay_groups import EpisodeDelaySampler


class W1196V6Env(W1196V5Env):
    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not self.cfg.pace_parameters:
            raise RuntimeError('V6 requires the frozen per-joint PACE parameters')
        if not hasattr(self, 'pace_delay_sampler'):
            self.pace_delay_sampler = EpisodeDelaySampler(self.num_envs, self.device,
                self.cfg.pace_extra_delay_steps, self.cfg.pace_randomization_profile)
            # Keep the legacy shared-delay diagnostic shape for existing V6 runs.
            values = self.pace_delay_sampler.extra
            self.pace_extra_delay = values[:, 0] if values.shape[1] == 1 else values
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        self.pace_delay_sampler.resample(ids)
        for name, actuator in self.scene['robot'].actuators.items():
            baseline = round(self.cfg.pace_parameters['joints'][name]['command_delay_seconds'] / self.physics_dt)
            actuator.update_time_lags(self.pace_delay_sampler.for_joint(name)[ids] + baseline, ids)
