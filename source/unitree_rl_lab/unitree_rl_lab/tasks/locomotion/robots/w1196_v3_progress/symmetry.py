import torch
from ..w1196_v2.mdp.symmetry import compute_symmetric_states as old_mirror


@torch.no_grad()
def compute_symmetric_states(env=None,obs=None,actions=None):
    base=obs
    if obs is not None:
        assert obs['critic'].shape[1]==3742
        base=obs.clone();base['critic']=obs['critic'][:,:3735]
    result,act=old_mirror(env=env,obs=base,actions=actions)
    if obs is not None:
        tail=obs['critic'][:,3735:]
        signs=torch.tensor([1.,-1.,-1.,1.,-1.,-1.,1.],device=tail.device)
        result['critic']=torch.cat((result['critic'],torch.cat((tail,tail*signs),dim=0)),dim=1)
    return result,act
