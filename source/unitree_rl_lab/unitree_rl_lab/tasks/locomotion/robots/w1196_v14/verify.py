"""Runtime checks before the first V14 PPO update."""
from types import SimpleNamespace
from isaaclab.utils.math import quat_apply, quat_apply_inverse

import torch

from .configuration import quiet_pose, stance_multiplier
from .disturbances import recovery_end, relaxation
from .symmetry import WalkingSymmetry


def symmetry_fixture():
    """A planted stance, same-phase hops and mismatched opposing trajectories cannot get full credit."""
    n, lag = 5, 15
    probe = WalkingSymmetry.__new__(WalkingSymmetry)
    probe.lag = lag
    probe.ids = list(range(12))
    probe.signs = torch.tensor([1, -1, -1, 1, 1, -1])
    probe.position = torch.zeros(lag, n, 2, 6)
    probe.stance = torch.zeros(lag, n, 2, dtype=torch.bool)
    probe.age = torch.zeros(n, dtype=torch.long)
    probe.last_command = torch.zeros(n, 3)
    probe.index = 0
    probe._env = SimpleNamespace(extras={})
    probe.rollout_counts = torch.zeros(24, 5)
    probe.metric_index = 0
    cmd = torch.tensor([[.30, 0., 0.]]).repeat(n, 1)
    cmd[4, 2] = .8
    data = SimpleNamespace(default_joint_pos=torch.zeros(n, 12), joint_pos=torch.zeros(n, 12))
    c = SimpleNamespace(net_forces_w=torch.zeros(n, 2, 3), current_air_time=torch.zeros(n, 2))
    class Scene(dict):
        pass
    scene = Scene(robot=SimpleNamespace(data=data))
    scene.sensors = {'contact_forces': SimpleNamespace(data=c)}
    env = SimpleNamespace(scene=scene, command_manager=SimpleNamespace(get_command=lambda key: cmd))
    sensor = SimpleNamespace(name='contact_forces', body_ids=[0, 1])
    for step in range(3 * lag + 2):
        side = (step // lag) % 2
        theta = torch.tensor(step * torch.pi / lag)
        q = data.joint_pos.reshape(n, 2, 6)
        q[:, 0] = .35 * theta.sin()
        q[:, 1] = -.35 * theta.sin() * probe.signs
        q[3, 1] += .30
        c.net_forces_w.zero_()
        c.net_forces_w[:, side, 2] = 60.
        c.current_air_time.zero_()
        c.current_air_time[:, 1-side] = .12
        c.net_forces_w[1, :, 2] = 55.  # planted double support
        c.current_air_time[1] = 0.
        c.net_forces_w[2, :, 2] = 0.   # airborne hop
        c.current_air_time[2] = .10
        scores = probe(env, sensor, .12)
    assert scores[0] > .999 and scores[1] == 0 and scores[2] == 0 and scores[3] < .01 and scores[4] == 0
    probe.reset([0])
    assert probe(env, sensor, .12)[0] == 0
    return scores.tolist()


def verify(env, export, contract):
    cfg = env.cfg
    assert export['gait_period'] == .6
    assert export['observations']['gait_phase']['params'] == {
        'gate_by_cmd': True, 'command_threshold': .05, 'stop_transition_time': 0.}
    assert list(cfg.scene.terrain.terrain_generator.sub_terrains) == ['flat']
    assert cfg.commands.base_velocity.rel_standing_envs == .22
    robot = env.scene['robot']
    for i in range(1, 7):
        left, right = (robot.actuators[f'{side}{i}'] for side in 'LR')
        for attr in ('stiffness', 'damping', 'armature', 'friction', 'dynamic_friction',
                     'viscous_friction', 'effort_limit', 'velocity_limit', '_saturation_effort'):
            torch.testing.assert_close(getattr(left, attr), getattr(right, attr))
    terms = env.reward_manager.active_terms
    assert 'walk_symmetry' in terms and 'standing_support' in terms and 'standing_joint_pos' in terms
    sym_cfg = env.reward_manager.get_term_cfg('walk_symmetry')
    assert sym_cfg.func.lag == 15 and sym_cfg.weight == 1.
    tensor_scores = symmetry_fixture()
    perturb = env.event_manager.get_term_cfg('horizontal_perturbation')
    term = perturb.func
    cmd = env.command_manager.get_command('base_velocity')
    with torch.no_grad():
        ticks, ends = env.episode_length_buf, recovery_end(env)
        cmd.zero_()
        ends.copy_(ticks)
        dev = (robot.data.joint_pos - robot.data.default_joint_pos).abs().sum(1)
        torch.testing.assert_close(quiet_pose(env), dev)
        for name in ('gait', 'feet_clearance'):
            rew = env.reward_manager.get_term_cfg(name)
            assert not rew.func(env, **rew.params).any()
        for group in (env.cfg.observations.policy, env.cfg.observations.critic):
            phase = group.gait_phase
            assert not phase.func(env, **phase.params).any()
        ends.fill_(int(ticks.max()) + 40)
        assert torch.all(quiet_pose(env) == 0) and torch.all(stance_multiplier(env) == 0)
        cmd[:, 2] = .6
        assert torch.all(quiet_pose(env) == 0) and torch.all(stance_multiplier(env) == 1)
        for name in ('gait', 'feet_clearance'):
            rew = env.reward_manager.get_term_cfg(name)
            torch.testing.assert_close(rew.func(env, **rew.params),
                                       rew.func(env, **dict(rew.params, moving_only=False)))
        # Exercise a deterministic force and displaced anchor in the two partitions.
        probe_start = env.common_step_counter
        cmd[::2] = 0.
        term.next_start.fill_(probe_start)
        before = robot.data.root_com_pos_w.clone()
        draws = []
        # Keep moving controls alongside exact zero commands; collect enough draws to observe rare long pulls.
        for _ in range(max(1, (1024 + env.num_envs - 1) // env.num_envs)):
            term.next_start.fill_(probe_start)
            term(env, None, **perturb.params)
            strong = term.is_strong
            assert not (strong & (term.is_tether | ~term.is_long | (cmd != 0.).any(1))).any()
            draws.append(torch.stack((term.length * env.step_dt, term.limit / term.weight,
                                       term.is_long.float(), strong.float()), dim=1))
        draws = torch.cat(draws)
        params = perturb.params
        durations, force_fractions, long_draws, strong_draws = draws.unbind(1)
        duration_distribution = {}
        for label, mask, ranges, force_ranges in (
                ('short', long_draws == 0., params['duration_s'], params['weight_fraction']),
                ('long', (long_draws > 0.) & (strong_draws == 0.), params['long_duration_s'], params['long_weight_fraction']),
                ('strong_standing_long', strong_draws > 0., params['long_duration_s'], params['strong_standing_weight_fraction'])):
            n = int(mask.sum())
            assert n > 0
            measured = durations[mask]
            assert measured.min() >= ranges[0] - 1.e-6 and measured.max() <= ranges[1] + 1.e-6
            amplitude = force_fractions[mask]
            assert amplitude.min() >= force_ranges[0] - 1.e-6 and amplitude.max() <= force_ranges[1] + 1.e-6
            duration_distribution[label] = dict(count=n, seconds=[float(measured.min()),float(measured.max())],
                                                fraction_of_weight=[float(amplitude.min()),float(amplitude.max())])
        ids = torch.arange(env.num_envs, device=env.device)
        term.is_tether[:] = ids % 2 == 0
        env.common_step_counter += 2
        term(env, None, **perturb.params)
        force = term.forces[:, 0, :2].norm(dim=1)
        assert torch.all(force > 0.) and torch.all(force <= term.limit + 1.e-4)
        assert torch.all(term.forces[:, 0, 2] == 0.) and torch.all(relaxation(env) > 0.)
        local = robot.permanent_wrench_composer.composed_force_as_torch[:, term.body_ids]
        world = quat_apply(robot.data.body_link_quat_w[:, term.body_ids], local)
        torch.testing.assert_close(world, term.forces, atol=1.e-4, rtol=1.e-5)
        torch.testing.assert_close(before, robot.data.root_com_pos_w, rtol=0., atol=0.)
        term.start.copy_(env.common_step_counter - term.length)
        term(env, None, **perturb.params)
        assert not term.forces.any()
        env.common_step_counter = probe_start
        impulse_check = impulse_response(env, term) if env.num_envs >= 2 else None
        env.reset()
        assert not relaxation(env).any()
        nominal_mass = float(term.mass[0])
    return dict(phase_gate_export=True, matched_nominal_joint_physics=True, flat_only=True,
                symmetry_case_scores=tensor_scores, pose_and_stance_gates_verified=True,
                displaced_anchor_generates_force_without_writing_root_pose=True,
                max_probe_force_N=float(force.max()), nominal_articulated_mass_kg=nominal_mass,
                measured_disturbance_draws=duration_distribution, physx_impulse=impulse_check, anchored_displacement_is_imposed_on_target_only=True,
                sustained_force_range_N=[nominal_mass * 9.81 * f for f in contract['horizontal_perturbation']['weight_fraction']],
                reset_clears_recovery=True, walking_hardware_acceptance=False)


def impulse_response(env, term):
    # Lift two simulated copies clear of all contact for this one preflight check. The
    # training perturbation never writes poses. Compare whole-body impulse with F*dt/m.
    robot = env.scene['robot']
    sim_ids = torch.arange(2, dtype=torch.long, device=env.device)
    pose = robot.data.root_link_pose_w[sim_ids].clone()
    pose[:, 2] += 1.
    robot.write_root_link_pose_to_sim(pose, env_ids=sim_ids)
    robot.write_root_velocity_to_sim(torch.zeros(2, 6, device=env.device), env_ids=sim_ids)
    q = robot.data.default_joint_pos[sim_ids].clone()
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=sim_ids)
    robot.set_joint_position_target(q, env_ids=sim_ids)
    # One warm step flushes pose writes, contact caches and any reset solver transients.
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)
    mass = robot.root_physx_view.get_masses()[:2].to(env.device)
    frac = (mass / mass.sum(1, keepdim=True))[:, :, None]
    torch.testing.assert_close(env._v14_mass_fractions[:2], frac)
    def com_velocity():
        return (frac * robot.data.body_com_lin_vel_w[:2]).sum(1)
    before = com_velocity()
    test = torch.zeros(2, 1, 3, device=env.device)
    test[1, 0, 0] = 12.
    local = quat_apply_inverse(robot.data.body_link_quat_w[:2, term.body_ids], test)
    robot.permanent_wrench_composer.set_forces_and_torques(
        forces=local, body_ids=term.body_ids, env_ids=sim_ids)
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)
    observed = (com_velocity() - before)[:, :2]
    expected = test[:, 0, :2] * env.physics_dt / mass.sum(1, keepdim=True)
    torch.testing.assert_close(observed, expected, rtol=.15, atol=.00065)
    return dict(force_N=[0., 12.], expected_delta_v_xy_mps=expected.tolist(),
                measured_delta_v_xy_mps=observed.tolist(), free_space=True)
