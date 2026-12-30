import numpy as np
import pytest
from rl_real_py.policy_runtime import ForwardStartPhase, Policy


def policy(slew=True):
    p=Policy.__new__(Policy)
    p.cmd=np.zeros(3,dtype=np.float32);p.effective_cmd=np.zeros(3,dtype=np.float32)
    p.cmd_min=np.array([-.3,-.3,-1.]);p.cmd_max=np.array([.6,.3,1.])
    p.command_slew=np.array([.5,.5,1.5],np.float32) if slew else None
    p.step_dt=.02;p.policy_step=0;p._command_last_step=None
    p.last_action=np.zeros(12);p.term_dims=[3];p.history_lengths=[15]
    return p


def test_training_slew_per_policy_step_not_publish_or_observation_call():
    p=policy();p.cmd[:]=[.6,.3,1.]
    for step in range(60):
        p.policy_step=step;value=p._observation_command().copy()
        np.testing.assert_allclose(value,np.minimum([.6,.3,1.],np.array([.01,.01,.03])*(step+1)),atol=6e-7)
        for _ in range(4):np.testing.assert_array_equal(p._observation_command(),value)
    p.reset();p.cmd[:]=0
    np.testing.assert_array_equal(p._observation_command(),[0,0,0])


def test_reversal_and_old_policies_and_invalid_commands():
    p=policy();p.cmd[0]=.6
    for step in range(60):p.policy_step=step;p._observation_command()
    p.cmd[0]=-.3;p.policy_step+=1
    assert p._observation_command()[0]==pytest.approx(.59,abs=1e-6)
    old=policy(False);old.cmd[:]=[.5,-.2,.8]
    np.testing.assert_array_equal(old._observation_command(),old.cmd)
    p.cmd[0]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):p._observation_command()


def phase_policy():
    p=policy(False)
    p.forward_start_phase=ForwardStartPhase(.6,.02,.4)
    p.obs_raw=np.zeros(31)
    p.obs_raw[3]=1.
    for step in range(30):
        p.policy_step=step
        p._observation_command()
    return p


@pytest.mark.parametrize('arrival',range(30))
def test_first_forward_tick_and_no_retrigger(arrival):
    p=phase_policy()
    p.cmd[0]=.5
    first=30+arrival
    expected=first+(20-first)%30
    for tick in range(first,expected+35):
        p.policy_step=tick
        for _ in range(2):
            assert p._observation_command()[0]==(0. if tick<expected else .5)
    p.cmd[:]=0.
    assert not p._observation_command().any()
    p.cmd[0]=.5
    assert p._observation_command()[0]==.5


@pytest.mark.parametrize('alternate',[(0,0,0),(-.3,0,0),(0,.3,0),(0,0,-1),(.5,.1,0),(.5,0,.1)])
def test_new_input_cancels_wait_immediately(alternate):
    p=phase_policy()
    p.policy_step=30
    p.cmd[0]=.5
    assert not p._observation_command().any() and p.forward_start_phase.waiting
    p.cmd[:]=alternate
    for tick in range(31,60):
        p.policy_step=tick
        np.testing.assert_array_equal(p._observation_command(),p.cmd)
        assert not p.forward_start_phase.waiting


def test_disturbance_and_policy_restart_discard_wait():
    p=phase_policy()
    p.policy_step=30
    p.cmd[0]=.5
    assert not p._observation_command().any()
    p.obs_raw[0]=1.
    assert p._observation_command()[0]==.5
    p.reset()
    assert p.forward_start_phase.quiet_since is None and not p.forward_start_phase.waiting


def test_heading_hold_wraparound_manual_priority_and_reset():
    from rl_real_py.policy_runtime import ForwardHeadingHold
    p = policy(False)
    p.forward_heading_hold = ForwardHeadingHold(.5, .2, 1., .05)
    p.obs_raw = np.zeros(31, dtype=np.float32)

    def sample(yaw_deg, request):
        half = np.deg2rad(yaw_deg) / 2
        p.obs_raw[3:7] = [np.cos(half), 0., 0., np.sin(half)]
        p.cmd[:] = request
        result = p._observation_command().copy()
        np.testing.assert_allclose(p.cmd, request)
        return result

    forward = [.5, 0., 0.]
    np.testing.assert_allclose(sample(179., forward), forward)
    assert sample(-176., forward)[2] == pytest.approx(-np.deg2rad(4.)*.5, abs=1e-6)
    assert sample(80., forward)[2] == pytest.approx(.2)
    for release in ([.5, 0., -.3], [.5, .1, 0.], [0., 0., 0.], [-.3, 0., 0.]):
        np.testing.assert_allclose(sample(90., release), release)
        np.testing.assert_allclose(sample(90., forward), forward)
        assert sample(110., forward)[2] < 0
    p.reset()
    np.testing.assert_allclose(sample(120., forward), forward)


def test_reverse_heading_hold_relatches_on_direction_changes():
    from rl_real_py.policy_runtime import ForwardHeadingHold
    hold = ForwardHeadingHold(.8, .2, 1., .05, include_reverse=True)

    def sample(vx, yaw, vy=0., turn=0.):
        angle = np.deg2rad(yaw) / 2
        return hold.apply(np.array([vx, vy, turn]), [np.cos(angle), 0., 0., np.sin(angle)])[2]

    assert sample(.5, 40.) == 0.
    assert sample(-.3, 20.) == 0.
    assert sample(-.3, 10.) == pytest.approx(.8 * np.deg2rad(9.))
    assert sample(-.3, -10.) == pytest.approx(.2)
    assert sample(.5, 50.) == 0.
    for vx, vy, turn in [(-.3, .1, 0.), (-.3, 0., -.3), (-.02, 0., 0.), (0., 0., 0.)]:
        assert sample(-.3, 60.) == 0.
        assert sample(-.3, 65.) < 0.
        assert sample(vx, 65., vy, turn) == turn
        assert sample(-.3, 60.) == 0.
