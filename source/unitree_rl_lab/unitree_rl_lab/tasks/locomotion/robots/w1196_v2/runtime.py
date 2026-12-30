"""Finite-value checks corresponding to the reference runner's check_for_nan."""

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper


class CheckedRslRlVecEnvWrapper(RslRlVecEnvWrapper):
    def step(self, actions):
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Non-finite V2 policy action")
        observations, rewards, dones, extras = super().step(actions)
        valid = torch.isfinite(rewards).all()
        for value in observations.values():
            valid = valid & torch.isfinite(value).all()
        if not valid:
            details = {name: (~torch.isfinite(value)).nonzero()[:10].tolist()
                       for name, value in observations.items() if not torch.isfinite(value).all()}
            if not torch.isfinite(rewards).all():
                details['reward'] = (~torch.isfinite(rewards)).nonzero()[:10].tolist()
            env = self.unwrapped
            details['reward_terms'] = {name: (~torch.isfinite(value)).nonzero()[:10].tolist()
                for name, value in env.reward_manager._episode_sums.items() if not torch.isfinite(value).all()}
            raise FloatingPointError("Non-finite observation or reward: " + repr(details))
        return observations, rewards, dones, extras
