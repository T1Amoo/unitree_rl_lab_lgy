"""Thirty-second cruise and matched-release screening for V8 checkpoint selection."""
import math

import numpy as np

from evaluate_quiet_walk import complete_swings
from evaluate_stand_pose import Replay
from transition_eval import trial


PHASES = (0, 10, 20)
SPEED_TOLERANCE_MPS = .01
CRUISE_LIMITS = dict(min_body_vx_mps=.45, stance_knee_margin_deg=6., swing_height_margin_cm=1.,
                     lateral_margin_m=.30, yaw_margin_deg=3., min_complete_swings_per_window=2)
BRAKE_LIMITS = dict(speed_match_mps=SPEED_TOLERANCE_MPS, max_tilt_deg=5., distance_margin_cm=3.,
                    tilt_margin_deg=3., quiet_speed_margin_mps=.03)


def gait_window(rows, sole_cm, knees):
    angles = np.rad2deg(rows[:, 23 + knees])
    stance, heights, counts = [], [], []
    for side, force_column in enumerate((-3, -4)):  # Replay writes R, L; output is L, R
        force = rows[:, force_column]
        support = angles[force > 5., side]
        swings = complete_swings(force, sole_cm[:, side])
        stance.append(float(support.mean()) if support.size else None)
        heights.append(float(np.median(swings)) if swings else None)
        counts.append(len(swings))
    return dict(body_vx_mps=float(rows[:, 4].mean()), stance_knee_deg_LR=stance,
                swing_height_cm_LR=heights, complete_swings_LR=counts)


def long_cruise(package):
    robot = Replay(package)
    dt = robot.policy.step_dt
    assert math.isclose(dt, .02) and math.isclose(robot.policy.gait_period, .6)
    duration = round(30./dt)
    knees = np.array([robot.dep['joint_names'].index('joint_' + joint) for joint in ('L4', 'R4')])
    geom = np.array([[robot.model.geom(f'{side}_sole_{i}').id for i in range(1, 7)] for side in ('left', 'right')])
    sizes = robot.model.geom_size[geom]
    trials = []
    for phase in PHASES:
        robot.command[:] = 0.
        robot.reset()
        for _ in range(150 + phase):
            robot.step()
            if robot.fallen:
                break
        result = dict(phase_offset_s=phase*dt, fell=bool(robot.fallen))
        trials.append(result)
        if robot.fallen:
            result.update(fall_phase='initial_stand')
            continue
        start = robot.data.xpos[robot.base, :2].copy()
        rot = robot.data.xmat[robot.base].reshape(3, 3)
        initial_yaw = np.arctan2(rot[1, 0], rot[0, 0])
        forward = np.array([np.cos(initial_yaw), np.sin(initial_yaw)])
        left = np.array([-forward[1], forward[0]])
        robot.command[:] = (.5, 0., 0.)
        running_start = len(robot.rows)
        clearance = []
        lateral, yaw = [], []
        for i in range(duration):
            robot.step()
            xy = robot.data.xpos[robot.base, :2]-start
            lateral.append(xy @ left)
            rot = robot.data.xmat[robot.base].reshape(3, 3)
            yaw.append(np.arctan2(rot[1, 0], rot[0, 0]))
            sole = (robot.data.geom_xpos[geom, 2] - abs(robot.data.geom_xmat[geom, 8])*sizes[..., 1]
                    - sizes[..., 0]).min(axis=1)
            clearance.append(100.*sole)
            if robot.fallen:
                result.update(fell=True, fall_phase='cruise', fall_after_s=(i+1)*dt)
                break
        yaw_deg = np.rad2deg(np.unwrap(np.array([initial_yaw, *yaw]))[1:]-initial_yaw)
        result.update(forward_m=float(xy @ forward), lateral_m=float(lateral[-1]),
                      yaw_deg=float(yaw_deg[-1]), max_abs_lateral_m=float(np.abs(lateral).max()),
                      max_abs_yaw_deg=float(np.abs(yaw_deg).max()))
        if not robot.fallen:
            rows = np.asarray(robot.rows[running_start:])
            clearance = np.asarray(clearance)
            result['windows'] = {}
            for name, begin, end in [('early', 3., 6.), ('late', 24., 30.)]:
                select = slice(round(begin/dt), round(end/dt))
                result['windows'][name] = gait_window(rows[select], clearance[select], knees)
    return dict(command_mps=.5, duration_s=30., early_s=[3.,6.], late_s=[24.,30.],
                contact_threshold_N=5., trials=trials)


def cruise_failures(current, reference):
    problems = []
    for test, ref in zip(current['trials'], reference['trials'], strict=True):
        label = f"cruise30_{test['phase_offset_s']:.1f}s"
        assert test['phase_offset_s'] == ref['phase_offset_s'] and not ref['fell']
        if test['fell']:
            problems.append([label, 'fell'])
            continue
        for key, margin in [('max_abs_lateral_m', CRUISE_LIMITS['lateral_margin_m']),
                            ('max_abs_yaw_deg', CRUISE_LIMITS['yaw_margin_deg'])]:
            if test[key] > ref[key]+margin:
                problems.append([label,key])
        for stage in ('early','late'):
            w, base = test['windows'][stage], ref['windows'][stage]
            if w['body_vx_mps'] < CRUISE_LIMITS['min_body_vx_mps']:
                problems.append([label,stage+'_speed'])
            if min(w['complete_swings_LR']) < CRUISE_LIMITS['min_complete_swings_per_window']:
                problems.append([label,stage+'_missing_swings'])
            for key, margin in [('stance_knee_deg_LR',CRUISE_LIMITS['stance_knee_margin_deg']),
                                ('swing_height_cm_LR',CRUISE_LIMITS['swing_height_margin_cm'])]:
                if any(v is None or abs(v-r)>margin for v,r in zip(w[key],base[key],strict=True)):
                    problems.append([label,stage+'_'+key])
    return problems


def tune_faster(robot, phase, max_trial, target):
    """Match pre-release speed by reducing the faster policy's command within [0,.5]."""
    best = max_trial
    lo, hi = 0., .5
    command = np.clip(.5*target/max_trial['pre_release_mean_vx'], .01, .499)
    for _ in range(7):
        result = trial(robot, float(command), 650, phase, directional=True)
        if result['fell']:
            return result
        speed = result['pre_release_mean_vx']
        mismatch = abs(speed-target)
        if mismatch < abs(best['pre_release_mean_vx']-target):
            best = result
        if mismatch <= SPEED_TOLERANCE_MPS:
            break
        if speed < target:
            lo = command
        else:
            hi = command
        command = (lo+hi)/2.
    return best


def same_speed_braking(package, stand_package, candidate, stand):
    robot = Replay(package)
    baseline = Replay(stand_package)
    trials, problems = [], []
    for phase in PHASES:
        key = f'fwd_5m_{phase}'
        a,b = candidate['transitions'][key], stand['transitions'][key]
        label = f'matched_brake_{phase*.02:.1f}s'
        if not a['fell'] and not b['fell']:
            va, vb = a['pre_release_mean_vx'], b['pre_release_mean_vx']
            if va > vb + SPEED_TOLERANCE_MPS:
                a = tune_faster(robot, phase, a, vb)
            elif vb > va + SPEED_TOLERANCE_MPS:
                b = tune_faster(baseline, phase, b, va)
        trials.append(dict(phase_offset_s=phase*.02, candidate=a, reference_76600=b))
        if a['fell'] or b['fell']:
            problems.append([label,'fall'])
            continue
        if abs(a['pre_release_mean_vx']-b['pre_release_mean_vx'])>SPEED_TOLERANCE_MPS:
            problems.append([label,'release_speeds_unmatched'])
            continue
        if a['brake_max_tilt_deg']>min(BRAKE_LIMITS['max_tilt_deg'], b['brake_max_tilt_deg']+BRAKE_LIMITS['tilt_margin_deg']):
            problems.append([label,'brake_tilt'])
        if a['brake_max_distance_cm']>b['brake_max_distance_cm']+BRAKE_LIMITS['distance_margin_cm']:
            problems.append([label,'brake_distance'])
        if a['residual_speed_rms_mps']>b['residual_speed_rms_mps']+BRAKE_LIMITS['quiet_speed_margin_mps']:
            problems.append([label,'settled_speed'])
    return dict(status='failed' if problems else 'passed', trials=trials, failures=problems)


def screen(package, stand_package, candidate, walk, stand):
    problems = cruise_failures(candidate['cruise_30s'], walk['cruise_30s'])
    matched = (dict(status='skipped_cruise', trials=[], failures=[]) if problems else
               same_speed_braking(package, stand_package, candidate, stand))
    return dict(passed_cruise=not problems, failures=problems+matched['failures'], matched_braking=matched,
                cruise_limits=CRUISE_LIMITS, brake_limits=BRAKE_LIMITS,
                walk_reference_sha256=walk['checkpoint_sha256'], stop_reference_sha256=stand['checkpoint_sha256'])
