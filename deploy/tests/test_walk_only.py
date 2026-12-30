"""Walking state transitions with real policy inference and no hardware I/O."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import time
import numpy as np
import pytest
from rl_real_py.deployment_config import load_settings
from rl_real_py.policy_runtime import Policy
from rl_real_py.walk_only import WalkOnlyController
from rl_real_py.joint_feedback import JointFeedbackFrame

ROOT = Path(__file__).resolve().parents[2]


def refresh(node):
    node._last_imu_rx = time.monotonic()
    node._joint_feedback = replace(node._joint_feedback, received_at=node._last_imu_rx)


def controller(package=None):
    cfg, run, root = load_settings(ROOT/'deploy/rl_real_py/configs/common.yaml')
    if package is not None:
        run = ROOT/'deploy/policies'/package
        cfg['tasks']['walk'] = str(run)
    n = Policy(cfg, run, root)
    n.preflight_only = True
    n._kb_cmd = np.zeros(3, np.float32)
    n._joy_cmd = np.zeros(3, np.float32)
    n._last_joy_rx = time.monotonic()
    n.ctrl_timeout = .4
    n.tick = 4
    n._prev_buttons = []
    n.deadzone = .12
    n.target_pub = n.default_real.copy()
    n.target_real = n.default_real.copy()
    n.get_logger = lambda: SimpleNamespace(warn=lambda *a, **k: None)
    n._current_state_ready = lambda: np.isfinite(n.obs_raw).all()
    n._capture_current_target = lambda: (setattr(n, 'target_pub', n.obs_raw[7:19].copy()) or True)
    n._clear_cmd_sources = lambda: (n.cmd.fill(0), n._kb_cmd.fill(0), n._joy_cmd.fill(0))
    n._close_log = lambda: None
    n._open_log = lambda p: None
    n._log_row = lambda *a: None
    n.published = []
    n._publish_target = lambda: n.published.append(n.target_pub.copy())
    m = WalkOnlyController(n, cfg, root)
    n.obs_raw[3:7] = [1, 0, 0, 0]
    n.obs_raw[7:19] = n.default_real
    n._last_imu_rx = time.monotonic()
    n._joint_feedback = JointFeedbackFrame(100, n._last_imu_rx, 0., n.default_real,
        np.zeros(12), np.zeros(12), np.zeros(12), np.ones(12, np.uint64),
        np.ones(12, np.uint8), np.zeros(12, np.uint64), (0, 0), (False, False), (0, 0))
    return n, m


def test_fresh_initial_capture_does_not_start_policy():
    n, m = controller()
    n.obs_raw[7:19] += .02
    m.tick()
    assert m.state == 'stand_ready' and m.active is None
    np.testing.assert_allclose(n.published[-1], n.obs_raw[7:19])


def test_readonly_verification_allows_disabled_motors_and_rejects_same_skew_as_walking():
    n, m = controller()
    f = n._joint_feedback
    disabled = replace(f, status=np.zeros(12, dtype=np.uint8))
    assert disabled.feedback_error(None, f.received_at, m.guards, require_enabled=False) is None
    assert disabled.feedback_error(None, f.received_at, m.guards, require_enabled=True)
    skewed = replace(f, age=np.array([.093] * 6 + [.001] * 6))
    for enabled in (False, True):
        assert skewed.feedback_error(None, f.received_at, m.guards, require_enabled=enabled)


def test_manual_start_then_stop_holds_last_target_and_requires_reset():
    n, m = controller(); m.tick()
    assert m.request('walk')
    assert m.state == 'walking'
    m.tick()
    saved = n.target_pub.copy()
    assert m.request('stop')
    assert m.state == 'stopped' and m.active is None
    np.testing.assert_array_equal(n.target_pub, saved)
    assert not m.request('walk')
    assert m.request('reset')
    assert m.state == 'stand_ready' and m.active is None


@pytest.mark.parametrize('package', [
    'w1196_walk_v2_25600', 'w1196_walk_v6_20200', 'w1196_baseline2_colleague_91600'])
@pytest.mark.parametrize('stop_button', ['b', 'start'])
def test_stop_then_lb_start_returns_without_back(package, stop_button, monkeypatch):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller(package); m.tick()
    def press(*names):
        buttons = [0]*15
        for name in names: buttons[m.buttons[name]] = 1
        m.joy(SimpleNamespace(axes=[0.]*6, buttons=buttons))
    press('lb', 'a'); m.tick(); press()
    assert m.state == 'walking'
    n.target_pub = n.default_real + .1
    press(stop_button)
    assert m.state == 'stopped' and m.active is None
    stopped_target = n.target_pub.copy()
    press(); press('lb', 'start')
    assert m.state == 'standing_transition' and m.active is None
    m.tick()
    np.testing.assert_array_equal(n.published[-1], stopped_target)
    clock[0] += m.stand_blend_time + .01
    refresh(n)
    m.tick()
    assert m.state == 'stand_ready' and m.active is None
    np.testing.assert_allclose(n.published[-1], n.default_real)


@pytest.mark.parametrize('change', ['stale_motor', 'fault'])
def test_return_after_stop_still_requires_healthy_feedback(change):
    n, m = controller(); m.tick(); m.request('stop')
    if change == 'stale_motor': n._joint_feedback.age[3] = 1.
    else: n._joint_feedback.status[3] = 14
    target = n.target_pub.copy()
    assert not m.request('return_stand')
    assert m.state == 'stopped' and m.active is None
    np.testing.assert_array_equal(n.target_pub, target)


@pytest.mark.parametrize('change', ['disabled', 'imu_nan', 'unknown_motor'])
def test_hard_feedback_faults_stop_output(change):
    n, m = controller(); m.tick(); assert m.request('walk')
    frame = n._joint_feedback
    if change == 'disabled': n._joint_feedback = replace(frame, status=np.array([0] + [1]*11))
    elif change == 'imu_nan': n.obs_raw[3] = np.nan
    else: n._joint_feedback = replace(frame, generation=np.zeros(12, np.uint64))
    before = len(n.published); m.tick()
    assert m.state == 'stopped' and m.active is None
    assert len(n.published) == before
    assert not m.request('reset')


@pytest.mark.parametrize('kind', ['skew', 'old_ros', 'backlog', 'missing', 'io_error'])
def test_timing_loss_reuses_coherent_frame_then_holds_and_resumes(monkeypatch, kind):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller()
    m.tick(); assert m.request('walk')
    clock[0] += .21
    refresh(n); m.tick()  # complete handover
    n._kb_cmd[0] = .3
    f = n._joint_feedback
    def arrive(ages, **fields):
        n._last_imu_rx = clock[0]
        frame = replace(f, stamp_ns=f.stamp_ns + round(1e9*(clock[0]-f.received_at)),
                        received_at=clock[0], age=np.array(ages), **fields)
        n._joint_feedback = frame
        n.obs_raw[7:19] = frame.position
        n.obs_raw[19:31] = frame.velocity

    n.tick = 0
    start = clock[0]
    held_target = None
    missed_history = None
    for tick in range(1, 20):
        clock[0], n.tick = start+tick*.005, tick
        # Left knee stalls; right feedback continues to arrive while the IMU changes.
        state = dict(position=f.position+1, velocity=f.velocity+2)
        if kind == 'skew':
            arrive([.025 + tick*.005]*6+[.0001]*6, **state)
        elif kind == 'old_ros':
            arrive([.001]*12, delivery_delay=.05, **state)
        elif kind == 'backlog':
            arrive([1e9]*12, backlog=(True, False), **state)
        elif kind == 'io_error':
            arrive([1e9]*12, io_errors=(1, 0), pending_bytes=(-1, 0), **state)
        else:
            n._joint_feedback = None
            n._last_imu_rx = clock[0]
        n.obs_raw[0] = .01*tick
        before = len(n.published)
        m.tick()
        assert m.state == 'walking' and len(n.published) == before + 1
        if tick == 4:
            assert m.inference_feedback is f
            np.testing.assert_array_equal(m.inference_obs[7:19], f.position)
            assert m.inference_obs[0] == pytest.approx(.04)
            np.testing.assert_allclose(n.cmd, [.3, 0., 0.])
        if tick == 9:
            held_target = n.target_pub.copy()
            held_step = n.policy_step
            missed_history = [buf.copy() for buf in n.hist.buffers]
        if tick > 9:
            np.testing.assert_array_equal(n.target_pub, held_target)
            assert n.policy_step == held_step
            for current, frozen in zip(n.hist.buffers, missed_history):
                np.testing.assert_array_equal(current, frozen)
    assert m.cached_inferences >= 1 and m.held_publications >= 11

    # A coherent new measurement resumes automatically. The first publication
    # is continuous, then the target reaches the new action over three 5ms ticks.
    n.tick = 20; clock[0] = start + .100
    arrive([.001]*12, position=f.position+.02, generation=f.generation+1,
           io_errors=(1,0) if kind == 'io_error' else (0,0))
    m.tick()
    np.testing.assert_array_equal(n.target_pub, held_target)
    assert m.inference_feedback is n._joint_feedback and n.policy_step == held_step+1
    assert m.state == 'walking' and m.feedback_recoveries == 1
    fresh_target = n.target_real.copy()
    for i in range(1, 4):
        n.tick += 1; clock[0] = start+.100+i*.005
        m.tick()
        np.testing.assert_allclose(n.target_pub, held_target+(fresh_target-held_target)*i/3, atol=1e-6)
    np.testing.assert_allclose(n._kb_cmd, [.3, 0., 0.])


def test_continued_one_leg_updates_cannot_extend_hard_timeout(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller(); m.tick(); assert m.request('walk')
    first = n._joint_feedback
    for i in range(1, 42):
        clock[0] = first.received_at + i*.005
        n.tick = i
        n._last_imu_rx = clock[0]
        n._joint_feedback = replace(first, received_at=clock[0], stamp_ns=first.stamp_ns+i,
                                    age=np.array([.025+i*.005]*6+[0.]*6))
        before = len(n.published); m.tick()
        if i < 40:
            assert m.state == 'walking' and len(n.published) == before+1
    assert m.state == 'stopped' and m.active is None
    assert not m.request('reset')


def test_late_recovery_cannot_erase_long_outage(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller(); m.tick(); assert m.request('walk')
    clock[0] += .195
    n._last_imu_rx = clock[0]
    m.tick()
    assert m.held_publications == 1 and m.state == 'walking'
    clock[0] += .006
    refresh(n); m.tick()
    assert m.state == 'stopped'
    assert m.request('reset')


@pytest.mark.parametrize('event', ['motor_fault','gamepad_timeout','manual','imu_timeout'])
def test_hard_stop_still_works_during_feedback_hold(monkeypatch, event):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller(); m.tick(); assert m.request('walk')
    f = n._joint_feedback
    clock[0] += .08
    n._joint_feedback = replace(f, age=np.full(12,.08), backlog=(True,False))
    m.tick()
    assert m.state == 'walking' and m.held_publications == 1
    if event == 'motor_fault':
        n._joint_feedback = replace(n._joint_feedback, fault_events=f.fault_events+1)
    if event == 'gamepad_timeout':
        m.command_source = 'gamepad'; n._last_joy_rx -= n.ctrl_timeout
    if event == 'imu_timeout': n._last_imu_rx -= 1.
    if event == 'manual': assert m.request('halt')
    m.tick()
    assert m.state == 'stopped' and m.active is None


@pytest.mark.parametrize('change', ['posture', 'tilt', 'command'])
def test_start_rejects_unready_posture_and_nonzero_input(change):
    n, m = controller(); m.tick()
    if change == 'posture': n.obs_raw[7] += .5
    elif change == 'tilt': n.obs_raw[3:7] = [np.cos(.3), 0, np.sin(.3), 0]
    else: n._joy_cmd[0] = .1
    assert not m.request('walk')
    assert m.active is None


def test_inference_failure_latches_until_manual_reset():
    n, m = controller(); m.tick(); assert m.request('walk')
    m.pending_target = None
    n._infer = lambda obs: (_ for _ in ()).throw(ValueError('injected ONNX failure'))
    m.tick()
    assert m.state == 'stopped' and m.active is None


def test_crouch_and_rise_unavailable():
    n, m = controller(); m.tick()
    assert not m.request('crouch') and not m.request('rise')


def test_gamepad_disconnect_stops_the_policy_instead_of_zero_command_stepping():
    n, m = controller(); m.tick()
    buttons = [0]*15
    buttons[0] = buttons[9] = 1
    m.joy(SimpleNamespace(axes=[0.]*6,buttons=buttons))
    assert m.state == 'walking' and m.command_source == 'gamepad'
    n._last_joy_rx -= 1.
    m.tick()
    assert m.state == 'stopped' and m.active is None


def test_real_gamepad_start_and_speed_clear_preserve_receive_time(monkeypatch):
    from rl_real_py.rl_real_common import RL_real

    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller()
    n.multi = m
    # Use the actual ROS callbacks, including command clearing during handover.
    n._clear_cmd_sources = lambda: RL_real._clear_cmd_sources(n)
    m.tick()
    buttons = [0]*15
    buttons[0] = buttons[9] = 1
    RL_real._on_joy(n, SimpleNamespace(axes=[0.]*6, buttons=buttons))
    m.tick()
    assert m.state == 'walking', 'A fresh LB+A message must survive the first control tick'

    for _ in range(10):
        clock[0] += .05
        refresh(n)
        RL_real._on_joy(n, SimpleNamespace(axes=[0.]*6, buttons=[0]*15))
        m.tick()
        assert m.state == 'walking'

    m.keys(' ')
    m.tick()
    assert m.state == 'walking', 'Zeroing speed must not impersonate a disconnect'
    np.testing.assert_array_equal(n.cmd, 0.)

    clock[0] += n.ctrl_timeout + .01
    refresh(n)
    m.keys(' ')  # Nor may clearing speed refresh an actually stale gamepad.
    m.tick()
    assert m.state == 'stopped' and m.active is None


@pytest.mark.parametrize('event', ['fault', 'driver_restart'])
def test_intervening_fault_latches_with_latest_feedback_already_healthy(event):
    n, m = controller(); m.tick(); assert m.request('walk')
    f = n._joint_feedback
    if event == 'fault':
        counts = f.fault_events.copy(); counts[2] += 1
        n._joint_feedback = replace(f, fault_events=counts)
    else:
        n._joint_feedback = replace(f, stamp_ns=f.stamp_ns - 1)
    before = len(n.published); m.tick()
    assert m.state == 'stopped' and len(n.published) == before
    assert m.request('reset')  # a new healthy frame allows explicit recovery
    m.tick()
    assert m.state == 'stand_ready'


def test_feedback_message_reorders_joint_data_and_metadata_together():
    from rl_real_py.rl_real_common import RL_real

    n, _ = controller()
    n.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_005_000_000))
    order = [*range(6, 12), *range(6)]
    ids = np.asarray(order)
    joint = SimpleNamespace(name=[n.real_joint_names[i] for i in order], position=ids,
                            velocity=ids + 12, effort=ids + 24,
                            header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)))
    msg = SimpleNamespace(joints=joint, age_seconds=ids*.001, generation=ids+100,
                          status=np.ones(12), fault_events=ids+7, pending_bytes=[0, 0],
                          backlog=[False, False], io_errors=[0, 0])
    RL_real._on_joint_feedback(n, msg)
    frame = n._joint_feedback
    np.testing.assert_array_equal(n.obs_raw[7:19], np.arange(12))
    np.testing.assert_array_equal(n.obs_raw[19:31], np.arange(12)+12)
    np.testing.assert_allclose(frame.age, np.arange(12)*.001)
    np.testing.assert_array_equal(frame.generation, np.arange(12)+100)
    np.testing.assert_array_equal(frame.fault_events, np.arange(12)+7)
    assert frame.delivery_delay == pytest.approx(.005)
    msg.age_seconds = [0.] * 11
    RL_real._on_joint_feedback(n, msg)
    assert n._joint_feedback is None and not n._received_joint


def test_delayed_handover_target_reinferred_on_fresh_feedback(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    n, m = controller(); m.tick(); assert m.request('walk')
    clock[0] += .05
    refresh(n)
    before = len(n.published); m.tick()
    assert m.state == 'walking' and len(n.published) == before+1
    assert m.pending_target is None and m.inference_feedback is n._joint_feedback


def test_first_csv_row_uses_feedback_from_handover_inference(monkeypatch, tmp_path):
    import csv
    from rl_real_py.rl_real_common import RL_real

    n, m = controller()
    n.multi, n.atomic_joint_feedback, n.record_policy_csv = m, True, True
    n.run_dir = tmp_path
    n._log_threads = []
    n._write_log = RL_real._write_log
    n._open_log = lambda p: RL_real._open_log(n, p)
    n._log_row = lambda terms, p: RL_real._log_row(n, terms, p)
    n._close_log = lambda: RL_real._close_log(n)
    n._log_queue = None
    m.tick()
    assert m.request('walk')
    # Driver publishes a different snapshot before first 50 Hz timer output.
    target_input_q = n.obs_raw[7:19].copy()
    frame = n._joint_feedback
    n._joint_feedback = replace(frame, stamp_ns=200, generation=frame.generation+1,
                                position=target_input_q+.01)
    n.obs_raw[7:19] = n._joint_feedback.position
    m.tick()
    n._close_log(); RL_real._join_logs(n)
    [path] = (tmp_path/'sim2real').glob('*.csv')
    with path.open() as f:
        [row] = list(csv.DictReader(f))
    assert int(row['joint_stamp_ns']) == frame.stamp_ns
    assert int(row['L1_generation']) == frame.generation[0]
    assert float(row['q0']) == pytest.approx(target_input_q[0])
    assert float(row['tau0']) == pytest.approx(frame.effort[0])
