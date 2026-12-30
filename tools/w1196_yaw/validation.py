"""Verify actual PhysX friction and partial reset isolation, not just cfg values."""
import torch
from unitree_rl_lab.tasks.locomotion.robots.w1196_yaw import runtime


def verify(env, contract):
    result = {'passed':True}
    robot = env.scene['robot']
    if contract['friction_enabled']:
        names = ['joint_friction_coeff','joint_dynamic_friction_coeff','joint_viscous_friction_coeff']
        nominal = torch.stack([getattr(robot.data,'default_'+name) for name in names],-1).clone()
        def actual():
            return torch.stack([getattr(robot.data,name) for name in names],-1).clone()
        before = actual()
        factors = env.joint_friction_factors.clone()
        torch.testing.assert_close(before, nominal*factors)
        assert (factors>=.8).all() and (factors<=1.2).all()
        torch.testing.assert_close(factors[...,0], factors[...,1])
        assert (before[...,1]<=before[...,0]).all()
        if env.num_envs > 1:
            assert not torch.equal(factors[0], factors[1])
        r = robot.joint_names.index('joint_R5'); l = robot.joint_names.index('joint_L5')
        assert not torch.equal(factors[:,r], factors[:,l])
        ids = torch.arange(0,env.num_envs,2,device=env.device)
        runtime.randomize_friction(env,ids)
        after = actual()
        torch.testing.assert_close(after[1::2], before[1::2])
        torch.testing.assert_close(after[ids], nominal[ids]*env.joint_friction_factors[ids])
        torch.testing.assert_close(nominal, torch.stack([getattr(robot.data,'default_'+name) for name in names],-1))
        physx = robot.root_physx_view.get_dof_friction_properties()
        torch.testing.assert_close(physx.cpu(),after.cpu())
        result.update(physx_friction_readback=True, partial_reset_isolation=True,
            sampled_from_nominal_not_previous_sample=True,nominal_defaults_preserved=True,
            joint_names=robot.joint_names, nominal_friction=nominal[0].cpu().tolist(),
            sampled_friction=after[:2].cpu().tolist())
    if contract['yaw_enabled']:
        for fn in (runtime.track_yaw,runtime.no_yaw_command,runtime.net_yaw):
            value=fn(env)
            assert value.shape==(env.num_envs,) and torch.isfinite(value).all()
        assert not runtime.cycle_error(env)[1].any()
        result.update(yaw_reward_shapes_finite=True,partial_window_excluded=True)
    env.reset()
    return result
