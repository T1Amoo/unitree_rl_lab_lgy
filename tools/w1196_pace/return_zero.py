"""Return the 12 model joints to zero with feedback. Default mode only observes."""
import argparse
import json
import os
import signal
import time

import numpy as np

from highspeed import joint_limits
from protocol import DT, NAMES, ROOT, guard_reason
from watch_joint_queue import same_process


# Encoder snapshot before the attended V8 return on 2026-11-18, L1..L6/R1..R6.
# Only the folded start and the settled stand were observed, not a full trace.
V8_FOLDED = np.array([-1.27851, -.17758, .00019, .25425, 1.05077, -.05055,
                      -1.25181, -.17033, .01125, .00324, 1.24151, -.07458])
V8_STAND = np.tile([-.1, 0., 0., .2, -.1, 0.], 2)
ARRIVAL_TOLERANCE = .03


def check_start(q, limits):
    if q.shape != (12,) or not np.isfinite(q).all():
        raise ValueError("invalid initial joint feedback")
    lower = limits[:, 0] - .02
    upper = limits[:, 1] + .02
    # Same folded recovery range as the attended default-pose return.
    upper[[4, 10]] = 1.10
    lower[[5, 11]] = limits[[5, 11], 0] - .10
    upper[[5, 11]] = limits[[5, 11], 1] + .10
    failures = [f"{name}={angle:.4f} rad outside [{lo:.3f}, {hi:.3f}]"
                for name, angle, lo, hi in zip(NAMES, q, lower, upper)
                if not lo <= angle <= hi]
    if failures:
        if np.max(np.abs(q - V8_FOLDED)) <= ARRIVAL_TOLERANCE:
            return [V8_STAND.copy(), np.zeros(12)]
        raise ValueError(", ".join(failures))
    return [np.zeros(12)]


def duration(displacement, speed):
    # V8 uses smoothstep with peak slope 1.5.
    return max(4., float(np.max(abs(displacement))) * 1.5 / speed)


def next_target(initial, measured, previous, elapsed, dt, speed):
    # All three vectors are offsets from the destination of this stage.
    direction = np.sign(initial)
    u = min(elapsed / duration(initial, speed), 1.)
    nominal = abs(initial) * (1. - u*u*(3. - 2.*u))
    remaining = np.maximum.reduce([nominal, direction * measured - .015,
                                   direction * previous - speed * min(dt, DT)])
    return direction * np.clip(remaining, 0., direction * previous)


def run(execute):
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Imu, JointState, Joy
    from std_msgs.msg import Float64MultiArray
    from coverage_campaign import contract
    from rl_real_py.hardware_adapter import joint_order, imu_to_body

    cfg = contract()
    topics = cfg["topics"]
    limits = joint_limits()
    if any(np.any((goal < limits[:, 0]) | (goal > limits[:, 1])) for goal in (np.zeros(12), V8_STAND)):
        raise ValueError("return destination outside the joint model")
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("w1196_return_zero")
    latest = {}
    aborted = []
    pub = None
    sent_motion = False
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: aborted.append("operator interrupted"))

    def receive(kind, msg):
        t = time.monotonic()
        if kind == "joint":
            idx = joint_order(msg.name, NAMES)
            row = dict(q=np.asarray(msg.position)[idx], dq=np.asarray(msg.velocity)[idx])
        elif kind == "imu":
            rot = msg.orientation
            w = msg.angular_velocity
            q, omega = imu_to_body([rot.w, rot.x, rot.y, rot.z], [w.x, w.y, w.z],
                                   cfg["hardware"]["imu_to_body_wxyz"])
            row = dict(quaternion=q, omega=omega)
        elif kind == "joy":
            if len(msg.buttons) < 15 or msg.buttons[1]:
                aborted.append("B pressed or invalid gamepad")
            row = dict(buttons=list(msg.buttons))
        else:
            row = dict(values=np.asarray(msg.data).reshape(12, 4))
        latest[kind] = dict(t=t, **row)

    def send(target):
        nonlocal sent_motion
        msg = Float64MultiArray()
        msg.data = target.tolist()
        pub.publish(msg)
        sent_motion = True

    cmd = topics["command"]

    def follow(goal, initial, speed):
        start = last = time.monotonic()
        previous = initial.copy()
        displacement = initial - goal
        checkpoint = abs(displacement)
        last_progress = np.full(12, start)
        settled = None
        while time.monotonic() - start < duration(displacement, speed) + 4.:
            rclpy.spin_once(node, timeout_sec=.001)
            now = time.monotonic()
            dt = now - last
            if dt < DT:
                continue
            reason = guard_reason(latest, now, previous)
            if reason or aborted or dt > .05:
                raise RuntimeError(reason or (aborted[0] if aborted else "control scheduling gap"))
            if pub.get_subscription_count() != 1 or node.count_publishers(cmd) != 1:
                raise RuntimeError("command topic ownership changed")
            q = latest["joint"]["q"]
            if np.any(q < np.minimum(initial, goal) - .02) or np.any(q > np.maximum(initial, goal) + .02):
                raise RuntimeError("measured joint left the return corridor")
            distance = abs(q - goal)
            moved = checkpoint - distance >= .004
            last_progress[moved | (abs(q-previous) < .010)] = now
            checkpoint[moved] = distance[moved]
            if np.any((distance > ARRIVAL_TOLERANCE) & (now-last_progress > .45)):
                raise RuntimeError("joint stalled during zero return")
            previous = goal + next_target(displacement, q-goal, previous-goal, now-start, dt, speed)
            send(previous)
            last = now
            arrived = (max(distance) <= ARRIVAL_TOLERANCE and max(abs(latest["joint"]["dq"])) <= .05
                       and max(abs(previous - goal)) < 1e-8)
            settled = (now if settled is None else settled) if arrived else None
            if settled is not None and now - settled >= .5:
                return
        raise RuntimeError("zero return timed out")

    try:
        for kind, typ, name in [("joint", JointState, "joint_state"), ("imu", Imu, "imu"),
                                ("joy", Joy, "gamepad"), ("health", Float64MultiArray, "motor_health")]:
            node.create_subscription(typ, topics[name], lambda m, k=kind: receive(k, m), 1)
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline and not aborted:
            rclpy.spin_once(node, timeout_sec=.01)
            if all(k in latest for k in ("joint", "imu", "joy", "health")):
                now = time.monotonic()
                if all(now - latest[k]["t"] <= (.4 if k == "joy" else .1) for k in latest):
                    break
        now = time.monotonic()
        if "joint" not in latest or now - latest["joint"]["t"] > .1:
            raise RuntimeError("no fresh joint feedback")
        initial = latest["joint"]["q"].copy()
        goals = check_start(initial, limits)
        if aborted:
            raise RuntimeError(aborted[0])
        if node.count_publishers(cmd) or node.count_subscribers(cmd) != 1:
            raise RuntimeError("expected an idle command topic and exactly one motor subscriber")
        reason = guard_reason(latest, now)
        if not execute:
            print(json.dumps(dict(position_check="PASS", enabled_readiness=reason or "PASS",
                                  command_sent=False, initial_q=initial.tolist(),
                                  waypoints=[g.tolist() for g in goals])))
            return
        if reason:
            raise RuntimeError(reason)
        records = [ROOT/"deploy"/"pace_runtime"/"PACE_motors.json",
                   ROOT/"deploy"/"runtime"/"W1196_motors.json"]
        drivers = [json.loads(p.read_text()) for p in records if p.is_file()]
        if not any(same_process(r) for r in drivers):
            raise RuntimeError("no verified motor driver process")
        pub = node.create_publisher(Float64MultiArray, cmd, 1)
        deadline = time.monotonic() + 2.
        while pub.get_subscription_count() != 1 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.01)
        initial = latest["joint"]["q"].copy()
        goals = check_start(initial, limits)
        speed = .15 if len(goals) > 1 else .30
        for goal in goals:
            initial = latest["joint"]["q"].copy()
            if np.all(goal == 0) and len(goals) > 1 and np.max(abs(initial - V8_STAND)) > ARRIVAL_TOLERANCE:
                raise RuntimeError("V8 stand was not maintained before zero return")
            follow(goal, initial, speed)
        print(json.dumps(dict(status="complete", feedback_q=latest["joint"]["q"].tolist(),
                              goal=goals[-1].tolist())))
    except BaseException:
        # Relieve the last target only when feedback is still healthy and we own the topic.
        if (sent_motion and pub.get_subscription_count() == 1 and node.count_publishers(cmd) == 1
                and guard_reason(latest, time.monotonic(), require_joy=False) is None):
            send(latest["joint"]["q"])
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        parser.error("source this robot's overlays and set ROS_LOCALHOST_ONLY=1")
    try:
        run(args.execute)
    except (RuntimeError, ValueError) as error:
        parser.exit(2, f"Zero return blocked: {error}\n")
