"""V8 actor mirror unchanged; H49 and paper PCA5 mirrored explicitly."""
import torch
from ..w1196_v2.mdp.symmetry import _mirror_maps, _J_PERM, _J_SIGN


def critic_map(dimension, device):
    # Nine V8 proprioceptive critic terms: 62 x 15. H49 x 15; PCA5 x 15 in stage II.
    if dimension not in (1665, 1740):
        raise ValueError(f'Unexpected HumoSlope critic layout: {dimension}')
    old_perm, old_sign = _mirror_maps('critic', 3735, device)
    perm = old_perm[:930].tolist(); sign = old_sign[:930].tolist()
    for frame in range(15):
        start = 930 + frame * 49
        perm.extend(start + (6-y)*7+x for y in range(7) for x in range(7))
        sign.extend([1.] * 49)
    if dimension == 1740:
        perm.extend(range(1665, 1740))
        sign.extend([1., -1., 1., 1., 1.] * 15)
    return torch.tensor(perm, device=device), torch.tensor(sign, device=device)


@torch.no_grad()
def compute_symmetric_states(env=None, obs=None, actions=None):
    augmented = None
    if obs is not None:
        count = obs.batch_size[0]; augmented = obs.repeat(2)
        for name in obs.keys():
            if name == 'policy':
                if obs[name].shape[-1] != 705:
                    raise ValueError('HumoSlope must preserve the V8 705D actor')
                perm, sign = _mirror_maps('policy', 705, obs[name].device)
            elif name == 'critic':
                perm, sign = critic_map(obs[name].shape[-1], obs[name].device)
            else:
                raise ValueError(f'Unmapped observation group {name}')
            augmented[name][count:] = obs[name][:, perm] * sign
    action_aug = None
    if actions is not None:
        sign = actions.new_tensor(_J_SIGN)
        action_aug = torch.cat((actions, actions[:, _J_PERM] * sign))
    return augmented, action_aug
