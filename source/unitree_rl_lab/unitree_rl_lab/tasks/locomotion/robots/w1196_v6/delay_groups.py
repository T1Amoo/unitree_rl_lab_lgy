"""Episode-wise command jitter; fitted per-joint delays are added by the environment."""
import torch

JOINTS = tuple(f'{s}{i}' for s in 'LR' for i in range(1, 7))
COLLEAGUE_GROUPS = {
    'legs': tuple(f'{s}{i}' for s in 'LR' for i in range(1, 6)),
    'ankle_roll': ('L6', 'R6'),
}


def delay_groups(profile):
    if profile == 'v6':
        return {'all_joints': JOINTS}
    if profile == 'colleague':
        return COLLEAGUE_GROUPS.copy()
    if profile == 'per_joint':
        return {name: (name,) for name in JOINTS}
    raise ValueError(f'Unknown randomization profile: {profile}')


class EpisodeDelaySampler:
    max_extra_steps = 4

    def __init__(self, num_envs, device, extra_range, profile):
        low, high = extra_range
        if type(low) is not int or type(high) is not int or not 0 <= low <= high <= self.max_extra_steps:
            raise ValueError(f'Expected extra delay range within 0..{self.max_extra_steps} physics steps')
        self.low, self.high = low, high
        self.groups = delay_groups(profile)
        self.columns = {joint: i for i, group in enumerate(self.groups.values()) for joint in group}
        self.extra = torch.zeros((num_envs, len(self.groups)), dtype=torch.int, device=device)

    def resample(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.extra.device)
        if ids.numel():
            self.extra[ids] = torch.randint(self.low, self.high + 1,
                (ids.numel(), self.extra.shape[1]), dtype=self.extra.dtype, device=self.extra.device)

    def for_joint(self, name):
        return self.extra[:, self.columns[name]]
