"""Penalize each loaded sole independently for missing midstance support."""
import torch

WEIGHT = -1.0


def cost_per_foot(loads, elapsed, previous, planned, weight_n):
    total = loads[..., 0]
    threshold = (.05 * total).clamp_min(1.)
    deficit = (1. - loads[..., 1:].amin(dim=-1) / threshold).clamp(0., 1.)
    duration = torch.where(previous > .04, previous, planned).clamp(.8 * planned, 1.6 * planned)
    phase = elapsed / duration
    # When contact greatly outlasts the expected stance it is sustained support again.
    supporting = ((phase >= .25) & (phase <= .75)) | (phase >= 1.5)
    return deficit * supporting * (total >= .20 * weight_n[:, None])


def configure(cfg, contract):
    from isaaclab.managers import RewardTermCfg
    from w1196_v13.step_sole_load import LoadedFootDeficit

    old = cfg.rewards.midstance_sole_load
    cfg.rewards.midstance_sole_load = RewardTermCfg(func=LoadedFootDeficit, weight=WEIGHT, params=old.params)
    ground = contract['midstance_sole_load']['ground_filter']
    contract['midstance_sole_load'] = dict(ground_filter=ground, weight=WEIGHT, min_region_share=.05,
        min_region_newtons=1., min_total_body_weight=.20, phase_window=[.25,.75], prolonged_support_from=1.5,
        duration='previous measured stance, clamped to 0.8-1.6 planned; first contact uses planned',
        aggregation='sum of independent instantaneous worst-region deficits; all command directions')


def verify_math(device='cpu'):
    # Right-only, left-only, both missing, sufficient, half threshold, unloaded, swing, landing, toe-off, prolonged.
    loads = torch.tensor([100.,50.,50.,50.,50.],device=device).expand(10,2,5).clone()
    loads[0,0,1] = loads[1,1,2] = 0.
    loads[2,:,3] = 0.
    loads[4,1,4] = 2.5
    loads[5:,:,4] = 0.
    loads[5] *= .1
    elapsed = loads.new_full((10,2),.10)
    elapsed[6],elapsed[7],elapsed[8],elapsed[9] = 0.,.02,.18,.40
    d = loads.new_full((10,1),.20)
    result = WEIGHT * cost_per_foot(loads,elapsed,d,d,loads.new_full((10,),100.)).sum(1)
    torch.testing.assert_close(result, loads.new_tensor([-1,-1,-2,0,-.5,0,0,0,0,-2]))
    return dict(synthetic_signed_rewards=result.tolist())


def verify(env):
    cfg = env.reward_manager.get_term_cfg('midstance_sole_load')
    assert cfg.weight == WEIGHT
    raw = cfg.func(env, **cfg.params)
    assert torch.isfinite(raw).all() and ((raw >= 0) & (raw <= 2)).all()
    return dict(weight=cfg.weight, **verify_math(env.device))
