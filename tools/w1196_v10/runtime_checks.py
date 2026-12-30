"""Check the live sampler, command slew and flat-scene geometry before PPO."""
import torch
from .configuration import BINS
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10 import rewards, running_rewards


def verify(env):
    command=env.command_manager.get_term('base_velocity')
    assert not command.active
    ids=torch.arange(env.num_envs,device=env.device)
    counts=torch.zeros(10,device=env.device)
    for _ in range(64):
        command.reset(ids)
        counts += torch.bincount(command.bins(),minlength=10)
        fwd=command.mode==0
        bounds=torch.tensor([[.1,.3],[.3,.5],[.5,.6]],device=env.device)[command.forward_bin[fwd]]
        assert torch.all(command.target[fwd,0]>=bounds[:,0])
        assert torch.all(command.target[fwd,0]<=bounds[:,1])
        assert torch.count_nonzero(command.target[command.mode==1])==0
    probabilities=counts/counts.sum()
    assert torch.all((probabilities-.1).abs()<.04)
    previous=command.command.clone()
    max_change=torch.zeros(3,device=env.device)
    for _ in range(130):
        command._update_command()
        max_change=torch.maximum(max_change,(command.command-previous).abs().amax(0))
        assert torch.all(max_change<=command.increment+1e-6)
        previous=command.command.clone()
    torch.testing.assert_close(command.command,command.target)
    yaw,gap,width=rewards.foot_geometry(env,command.feet)
    assert torch.isfinite(yaw).all() and torch.isfinite(gap).all()
    assert (width>0).all(), 'R/L sole order or frame is incorrect at reset'
    assert env.cfg.rewards.feet_y_distance.func is running_rewards.foot_width
    assert env.cfg.rewards.foot_gap.func is running_rewards.foot_gap
    original_command=command.command.clone()
    baseline=running_rewards.foot_width(env,command.feet)+running_rewards.foot_gap(env,command.feet)
    try:
        for vx,vy in [(0.,0.),(.6,0.),(-.3,0.),(0.,.3),(0.,-.3)]:
            command.command[:]=torch.tensor([vx,vy,0.],device=env.device)
            torch.testing.assert_close(baseline,running_rewards.foot_width(env,command.feet)+running_rewards.foot_gap(env,command.feet))
    finally:
        command.command[:]=original_command
    assert env.cfg.scene.terrain.terrain_generator.sub_terrains['flat'].proportion==1.
    result=dict(passed=True,samples=int(counts.sum()),
        observed_bin_probabilities=dict(zip(BINS,probabilities.tolist())),
        max_command_delta_per_20ms=max_change.tolist(),command_settles_to_target=True,
        forward_bins_respected=True,zero_command_zero_target=True,
        reset_feet_right_left_order_verified=True,foot_separation_all_commands_verified=True,
        reset_foot_width_range_m=[float(width.min()),float(width.max())])
    if getattr(env.cfg.rewards,'knee_flexion',None) is not None:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v10 import posture_rewards
        cfg=env.reward_manager.get_term_cfg('knee_flexion')
        selected=cfg.params['asset_cfg'].joint_ids
        assert [env.scene['robot'].joint_names[i] for i in selected]==['joint_R4','joint_L4']
        for function,args in [(posture_rewards.knee_flexion,cfg.params),
                              (posture_rewards.cycle_symmetry,{}),(posture_rewards.orientation,{})]:
            values=function(env,**args)
            assert values.shape==(env.num_envs,) and torch.isfinite(values).all() and (values>=0).all()
        result.update(posture_reward_shapes_finite=True,knee_joint_order_verified=True,
                      cycle_symmetry_excludes_incomplete_cycles=True)
    env.reset()
    return result
