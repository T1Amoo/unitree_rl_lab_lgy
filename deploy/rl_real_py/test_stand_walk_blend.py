from types import SimpleNamespace

import numpy as np
import pytest

from rl_real_py.policy_runtime import Policy, StandWalkBlend


def actor(value):
    p = SimpleNamespace(
        num_actions=12, motion=None, gait_gate_by_cmd=True, gait_constant_zero=False, step_dt=.02,
        cmd_min=np.zeros(3), cmd_max=np.zeros(3), hist=object(), policy_step=0,
        command_slew=None, forward_start_phase=None, _command_last_step=None,
        action_clip=5., target_clip=None, action_scale=np.ones(12), action_offset=np.zeros(12),
        default_sim=np.zeros(12), real2sim=list(range(12)), sim2real=list(range(12)),
        obs_raw=np.zeros(31), last_action=np.zeros(12), effective_cmd=np.zeros(3),
        cmd=np.zeros(3), _infer=lambda x: np.full(12, value),
    )
    p.reset = lambda: p.last_action.fill(0.)
    p.observation = lambda: p.last_action
    return p


def test_handoff_clips_before_blending_and_keeps_shadow_warm():
    walk, stand = actor(10.), actor(-10.)
    mix = StandWalkBlend(walk, stand)
    samples = []
    def stand_infer(obs):
        samples.append((stand.obs_raw.copy(), stand.cmd.copy(), stand.policy_step, obs.copy()))
        return np.full(12, -10.)
    stand._infer = stand_infer
    for tick, command in enumerate([0] + [1]*10 + [0]*10):
        walk.effective_cmd[1] = command
        walk.policy_step = tick
        walk.obs_raw.fill(tick)
        previous = walk.last_action.copy()
        walk.last_action = mix.action(None)
        t = (tick if tick <= 10 else 20-tick)/10
        assert mix.walk_weight == pytest.approx(t*t*(3-2*t))
        np.testing.assert_allclose(walk.last_action, 10*mix.walk_weight-5, atol=1e-6)
        raw, cmd, step, observed_previous = samples[-1]
        np.testing.assert_array_equal(raw, walk.obs_raw)
        np.testing.assert_array_equal(cmd, 0.)
        np.testing.assert_array_equal(observed_previous, previous)
        assert step == tick


def test_reversal_and_new_handover_start_from_current_weight_and_quiet():
    walk, stand = actor(1.), actor(-1.)
    mix = StandWalkBlend(walk, stand)
    walk.effective_cmd[2] = .1
    for _ in range(5):
        mix.action(None)
    assert mix.walk_weight == .5
    walk.effective_cmd.fill(0.)
    mix.action(None)
    assert mix.walk_weight == pytest.approx(.352)
    walk.hist = object()
    np.testing.assert_array_equal(mix.action(None), -1.)
    assert mix.walk_weight == 0.
    stand._infer = lambda _: np.full(12, np.inf)
    with pytest.raises(ValueError, match='finite'):
        mix.action(None)


def test_incompatible_joint_orders_rejected():
    walk, stand = actor(1.), actor(-1.)
    stand.sim2real.reverse()
    with pytest.raises(ValueError, match='sim2real'):
        StandWalkBlend(walk, stand)


def walking_actor():
    walk = actor(1.)
    walk.cmd_min = np.array([-.3, -.3, -1.], np.float32)
    walk.cmd_max = np.array([.5, .3, 1.], np.float32)
    walk.effective_cmd = np.zeros(3, np.float32)
    return walk


def advance(mix, requested):
    walk = mix.walk
    walk.policy_step += 1
    walk.cmd[:] = requested
    cmd = Policy._observation_command(walk).copy()
    np.testing.assert_array_equal(Policy._observation_command(walk), cmd)
    mix.action(cmd)
    return cmd, mix.walk_weight


def test_stick_release_reaches_zero_before_stand_handoff():
    walk, stand = walking_actor(), actor(-1.)
    mix = StandWalkBlend(walk, stand)
    np.testing.assert_allclose(walk.command_slew, [1., .6, 2.])
    command = np.array([.5, -.3, 1.])
    for i in range(1, 26):
        applied, _ = advance(mix, command)
        np.testing.assert_allclose(applied, i/25 * command, atol=5e-7)
        np.testing.assert_array_equal(stand.cmd, 0.)
    assert mix.walk_weight == 1.
    for i in range(1, 25):
        applied, weight = advance(mix, [0.,0.,0.])
        np.testing.assert_allclose(applied, (1 - i/25) * command, atol=5e-7)
        assert weight == 1.
    applied, weight = advance(mix, [0.,0.,0.])
    np.testing.assert_array_equal(applied, 0.)
    assert .9 < weight < 1.
    for _ in range(9):
        applied, weight = advance(mix, [0.,0.,0.])
    assert weight == 0.


def test_reversal_does_not_switch_to_stand_on_zero_crossing():
    mix = StandWalkBlend(walking_actor(), actor(-1.))
    for _ in range(10):
        advance(mix, [.5,0.,0.])
    assert mix.walk_weight == 1.
    for _ in range(15):
        applied, weight = advance(mix, [-.3,0.,0.])
        assert weight == 1.
    assert applied[0] < 0.
    for _ in range(10):
        advance(mix, [0.,0.,0.])
    reversing_from = mix.walk_weight
    assert 0 < reversing_from < 1.
    _, weight = advance(mix, [0.,.3,0.])
    assert reversing_from < weight <= 1.


def test_pair_ramp_respects_trained_rates_and_disabled_axis():
    walk = walking_actor()
    walk.command_slew = np.array([.5, 2., .8])
    walk.cmd_min[1] = walk.cmd_max[1] = 0.
    mix = StandWalkBlend(walk, actor(-1.), command_ramp_s=1.)
    np.testing.assert_allclose(walk.command_slew, [.5, 0., .8])
    applied, _ = advance(mix, [.5, .3, 1.])
    np.testing.assert_allclose(applied, [.01, 0., .016])


@pytest.mark.parametrize('invalid', [0., -1., np.nan, np.inf, True])
def test_ramp_configuration_rejects_invalid_duration(invalid):
    with pytest.raises(ValueError, match='stand_walk_command_ramp_s'):
        StandWalkBlend(walking_actor(), actor(-1.), invalid)


def configured_bridge(tmp_path):
    import hashlib
    walk, stand = walking_actor(), actor(1.)
    cfg = dict(residual_limit_deg=2., hold_s=.5, release_s=.8)
    for role, policy in (('walk', walk), ('stand', stand)):
        policy.run_dir = tmp_path / role
        exported = policy.run_dir / 'exported'
        exported.mkdir(parents=True)
        (exported / 'policy.onnx').write_bytes(role.encode())
        cfg[role + '_policy'] = role
        cfg[role + '_onnx_sha256'] = hashlib.sha256(role.encode()).hexdigest()
    return walk, stand, cfg


def test_stop_bridge_only_during_settling_then_returns_to_raw_stand(tmp_path):
    walk, stand, cfg = configured_bridge(tmp_path)
    mix = StandWalkBlend(walk, stand, stop_bridge=cfg)
    np.testing.assert_array_equal(mix.action(None), 1.)  # unperturbed manual entry
    for _ in range(25):
        advance(mix, [.5,0.,0.])
    for _ in range(25):
        advance(mix, [0.,0.,0.])
    assert mix.stop_age == 0.
    limit = np.deg2rad(2.)
    for i in range(1,68):
        walk.policy_step += 1
        a = mix.action(None)
        t = np.clip((i*.02 - .5)/.8, 0., 1.)
        g = t*t*(3. - 2.*t)
        expected_stand = (1-g)*limit + g
        np.testing.assert_allclose(a, mix.walk_weight + (1-mix.walk_weight)*expected_stand, atol=3e-7)
    assert mix.stop_age is None and mix.walk_weight == 0.
    np.testing.assert_array_equal(mix.action(None), 1.)


def test_short_stick_pulse_and_mid_stop_restart(tmp_path):
    walk, stand, cfg = configured_bridge(tmp_path)
    mix = StandWalkBlend(walk, stand, stop_bridge=cfg)
    for _ in range(4):
        advance(mix, [.5,0.,0.])
    for _ in range(4):
        advance(mix, [0.,0.,0.])
    assert 0 < mix.walk_weight < 1. and mix.stop_age == 0.
    previous = mix.walk_weight
    _, weight = advance(mix, [.5,0.,0.])
    assert weight > previous and mix.stop_age == .02
    advance(mix, [0.,0.,0.])
    assert mix.stop_age == 0.   # next release starts its own protection window
    walk.hist = object()
    np.testing.assert_array_equal(mix.action(None), 1.)
    assert mix.stop_age is None and not mix.was_moving


def test_stop_bridge_scopes_to_names_and_rejects_changed_weights(tmp_path):
    walk, stand, cfg = configured_bridge(tmp_path)
    other = StandWalkBlend(walk, stand, stop_bridge={**cfg, 'stand_policy':'different'})
    assert other.stop_action_limit is None
    with pytest.raises(ValueError, match='stand ONNX'):
        StandWalkBlend(walk, stand, stop_bridge={**cfg, 'stand_onnx_sha256':'abcd'})


def test_stand_role_of_clockless_low_speed_actor_always_sees_zero_command():
    walk, stand = walking_actor(), walking_actor()
    stand.gait_gate_by_cmd = False
    with pytest.raises(ValueError, match='clockless'):
        StandWalkBlend(walk, stand)
    stand.gait_constant_zero = True
    mix = StandWalkBlend(walk, stand)
    for _ in range(30):
        stand.cmd[:] = [.1, -.1, .1]
        advance(mix, [.3, .1, .5])
        np.testing.assert_array_equal(stand.cmd, np.zeros(3))


def test_constant_phase_stays_zero_in_all_history_frames_on_nonzero_commands(tmp_path):
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[2]
    source = root / 'deploy/policies/w1196_v15_recovery_6500'
    if not (source / 'exported/policy.pt').is_file():
        pytest.skip('W1196 integration fixture requires the packaged local reference actor')
    params = tmp_path / 'params'
    params.mkdir()
    (params / 'agent.yaml').symlink_to(source / 'params/agent.yaml')
    for filename in ('exported', 'pace_parameters.json'):
        (tmp_path / filename).symlink_to(source / filename)
    dep = yaml.safe_load((source / 'params/deploy.yaml').read_text())
    dep['observations']['gait_phase']['params'] = {'constant_zero': True}
    for name in ('lin_vel_x', 'lin_vel_y', 'ang_vel_z'):
        dep['commands']['base_velocity']['ranges'][name] = [-.3, .3]
    (params / 'deploy.yaml').write_text(yaml.safe_dump(dep, sort_keys=False))
    policy = Policy({'inference_backend': 'torch', 'publish_rate': 200,
                     'joint_index_in_real': [n.removeprefix('joint_') for n in dep['joint_names']]},
                    tmp_path, root)
    policy.obs_raw[3] = 1.
    for i, value in enumerate(([.3, -.2, .1], [0., 0., 0.], [-.2, .3, 0.]) * 7):
        policy.policy_step = i
        policy.cmd[:] = value
        obs = policy.observation()
        assert obs.shape == (705,)
        np.testing.assert_array_equal(obs[-30:], 0.)
        cmd = policy.hist.buffers[policy.obs_names.index('velocity_commands')][-1]
        scale = policy.term_scales[policy.obs_names.index('velocity_commands')]
        np.testing.assert_allclose(cmd, np.asarray(value) * scale, atol=1e-6)
