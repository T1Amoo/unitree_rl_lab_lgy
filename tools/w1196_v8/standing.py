"""Small-command standing and two-cycle heading error for V8 flat continuation."""
import torch

from w1196_yaw.configuration import add_heading_window


def configure(cfg, *, nominal_pose=False):
    gate = dict(command_threshold=0.05, stop_transition_time=0.0)
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.gait_phase.params.update(gate_by_cmd=True, **gate)
    for term in (cfg.rewards.gait, cfg.rewards.feet_clearance):
        term.params.update(moving_only=True, **gate)
    if nominal_pose:
        from isaaclab.managers import RewardTermCfg
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v2_stop.rewards import standing_joint_pos_l1
        cfg.rewards.standing_joint_pos = RewardTermCfg(func=standing_joint_pos_l1, weight=-1.0, params=dict(gate))
        assert getattr(cfg.rewards, 'net_yaw', None) is None
        heading_or_pose = dict(standing_pose_weight=-1.0, standing_pose_metric='sum of absolute physical joint offsets from default, all 12 in radians',
                               net_yaw_weight=0.0)
    else:
        add_heading_window(cfg)
        heading_or_pose = dict(net_yaw_weight=cfg.rewards.net_yaw.weight, yaw_window_s=2*cfg.gait.period)
    return dict(**gate, phase_rewards=['gait', 'feet_clearance'],
                command_norm='L2(vx, vy, yaw_rate)', period_s=cfg.gait.period,
                **heading_or_pose,
                standing_sample_fraction=cfg.commands.base_velocity.rel_standing_envs)


def verify(env, export, contract):
    """Check both sides of the gate against the live managers, then restore the commands."""
    threshold = contract['command_threshold']
    params = dict(gate_by_cmd=True, command_threshold=threshold, stop_transition_time=0.0)
    assert export['observations']['gait_phase']['params'] == params
    command = env.command_manager.get_command('base_velocity')
    saved = command.clone()
    probes = [(0., 0., 0.), (0.04, 0., 0.), (threshold, 0., 0.),
              (0., -0.1, 0.), (0., 0., 0.1)]
    pose_check = 'standing_pose_weight' in contract
    if pose_check:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import mdp
        terms = env.reward_manager.active_terms
        assert 'net_yaw' not in terms and 'base_yaw' in terms and 'track_ang_vel_z' in terms
        pose = env.reward_manager.get_term_cfg('standing_joint_pos')
        assert pose.weight == -1.0 and env.scene['robot'].data.joint_pos.shape[1] == 12
        probes.extend([(.5,0.,0.),(-.3,0.,0.),(0.,.3,0.),(0.,0.,-1.)])
        # Deterministic postures independent of the randomly sampled reset pose.
        from types import SimpleNamespace
        reference = env.scene['robot'].data.default_joint_pos
        angles = SimpleNamespace(default_joint_pos=reference, joint_pos=reference.clone())
        fixture = SimpleNamespace(scene={'robot': SimpleNamespace(data=angles)}, command_manager=env.command_manager)
        if 'recovery_step' in contract:
            fixture._v8_balance = {'relax': torch.zeros_like(command[:,0])}
        command.zero_()
        torch.testing.assert_close(pose.func(fixture, **pose.params), torch.zeros_like(command[:,0]))
        if pose.params.get('deadband') == 0.0:
            assert contract['recovery_step']['pose_deadband_rad'] == 0.
            angles.joint_pos[:, ::2] += .01
            angles.joint_pos[:, 1::2] -= .01
            torch.testing.assert_close(pose.func(fixture, **pose.params), torch.full_like(command[:, 0], .12))
            angles.joint_pos.copy_(reference)
        angles.joint_pos[:, 0] += .25
        torch.testing.assert_close(pose.func(fixture, **pose.params), torch.full_like(command[:,0], .25 - pose.params.get('deadband',0.)))
    try:
        for i, probe in enumerate(probes):
            command[:] = command.new_tensor(probe)
            active = i >= 2
            if pose_check:
                deviation = mdp.joint_deviation_l1(env)
                if 'recovery_step' in contract:
                    from w1196_v8.recovery_step import state
                    data = env.scene['robot'].data
                    deviation = ((data.joint_pos-data.default_joint_pos).abs()-pose.params['deadband']).clamp_min(0).sum(1)
                    deviation *= 1-state(env)['relax']
                    if contract.get('pull_recovery', {}).get('exact_zero_only') and any(probe):
                        deviation = mdp.joint_deviation_l1(env)
                actual = pose.func(env, **pose.params)
                torch.testing.assert_close(actual, torch.zeros_like(actual) if active else deviation)
                if active:
                    torch.testing.assert_close(pose.func(fixture, **pose.params), torch.zeros_like(actual))
            for group in (env.cfg.observations.policy, env.cfg.observations.critic):
                term = group.gait_phase
                phase = term.func(env, **term.params)
                expected = torch.full_like(phase[:, 0], float(active))
                torch.testing.assert_close(phase.norm(dim=1), expected)
                if pose_check and active:
                    torch.testing.assert_close(phase, term.func(env, gate_by_cmd=False))
            for name in contract['phase_rewards']:
                term = env.reward_manager.get_term_cfg(name)
                scored = term.func(env, **term.params)
                base_args = dict(term.params, moving_only=False)
                original = term.func(env, **base_args)
                torch.testing.assert_close(scored, original if active else torch.zeros_like(original))
    finally:
        command.copy_(saved)
    return dict(passed=True, commands_tested=probes, export_gait_params=params, standing_pose_checked=pose_check)
