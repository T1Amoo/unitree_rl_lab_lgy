"""V8 flat 75000 continuation. Keep loaded quiet standing separate from the moving gait."""
import torch
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import mdp


def quiet_loaded_stance(env, sensor_cfg, command_threshold, stop_transition_time,
                        full_force_n=20.0, joint_speed_rms=0.25):
    """A foot touching with negligible load earns negligible credit."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    support = (force.amin(dim=1) / full_force_n).clamp(0.0, 1.0)
    speed_sq = env.scene['robot'].data.joint_vel.square().mean(dim=1)
    stand = 1.0 - mdp.gait_motion_weight(env, command_threshold, stop_transition_time)
    return stand * support * torch.exp(-speed_sq / joint_speed_rms**2)


def configure(cfg, agent, contract):
    gate = dict(command_threshold=0.01, stop_transition_time=0.4)
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.gait_phase.params.update(gate)
    for term in (cfg.rewards.gait, cfg.rewards.feet_clearance, cfg.rewards.standing_joint_pos):
        term.params.update(gate)
    contact = SceneEntityCfg('contact_forces', body_names=['Link_R6', 'Link_L6'], preserve_order=True)
    cfg.rewards.quiet_loaded_stance = RewardTermCfg(func=quiet_loaded_stance, weight=0.35,
        params=dict(sensor_cfg=contact, full_force_n=20., joint_speed_rms=0.25, **gate))
    cfg.commands.base_velocity.rel_standing_envs = 0.2
    # This is the learning rate stored in the 75000 optimizer (rounded).
    agent.algorithm.schedule = 'fixed'
    agent.algorithm.learning_rate = 1.5e-5
    contract.update(**gate, standing_sample_fraction=0.2, quiet_loaded_weight=0.35,
                    minimum_foot_full_credit_n=20., joint_speed_rms_rad_s=0.25,
                    schedule=agent.algorithm.schedule, learning_rate=agent.algorithm.learning_rate,
                    track_xy_weight=cfg.rewards.track_lin_vel_xy.weight,
                    track_yaw_weight=cfg.rewards.track_ang_vel_z.weight)


def verify(env, export, contract):
    """Probe the live managers at cruise, through the stop blend, and on restart."""
    gait_params = dict(gate_by_cmd=True, command_threshold=contract['command_threshold'],
                       stop_transition_time=contract['stop_transition_time'])
    assert export['observations']['gait_phase']['params'] == gait_params
    assert env.reward_manager.get_term_cfg('standing_joint_pos').weight == -1.0
    assert env.reward_manager.get_term_cfg('quiet_loaded_stance').weight == 0.35
    assert 'net_yaw' not in env.reward_manager.active_terms
    assert env.cfg.commands.base_velocity.rel_standing_envs == 0.2
    cmd = env.command_manager.get_command('base_velocity')
    step = env.episode_length_buf
    saved_command, saved_steps = cmd.clone(), step.clone()
    saved_phase = getattr(env, '_gait_motion_state', None)
    cases = [((.5,0,0),0,1.), ((0,0,0),10,.5), ((0,0,0),25,0.),
             ((-.3,0,0),26,1.), ((0,.3,0),27,1.), ((0,0,-1),28,1.), ((.02,0,0),29,1.)]
    try:
        for command, offset, expected in cases:
            step.fill_(50 + offset)
            cmd[:] = cmd.new_tensor(command)
            phase = env.cfg.observations.policy.gait_phase
            weighted = phase.func(env, **phase.params)
            reference = phase.func(env, gate_by_cmd=False)
            torch.testing.assert_close(weighted, reference * expected, atol=2e-5, rtol=1e-5)
            for name in ('gait','feet_clearance'):
                term = env.reward_manager.get_term_cfg(name)
                full = term.func(env, **dict(term.params, moving_only=False))
                torch.testing.assert_close(term.func(env, **term.params), full*expected, atol=2e-5, rtol=1e-5)
            posture = env.reward_manager.get_term_cfg('standing_joint_pos')
            torch.testing.assert_close(posture.func(env, **posture.params),
                                       mdp.joint_deviation_l1(env)*(1.-expected), atol=2e-5, rtol=1e-5)
            quiet = env.reward_manager.get_term_cfg('quiet_loaded_stance')
            value = quiet.func(env, **quiet.params)
            assert torch.isfinite(value).all() and value.min() >= 0 and value.max() <= 1. - expected + 2e-5
    finally:
        cmd.copy_(saved_command)
        step.copy_(saved_steps)
        env._gait_motion_state = saved_phase
    return dict(passed=True, cases=cases, dt=env.step_dt, exported_gate=gait_params)
