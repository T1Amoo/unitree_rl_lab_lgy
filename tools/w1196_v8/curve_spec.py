"""A dyno-constrained candidate envelope, not a measured full torque-speed curve."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def candidate():
    path = ROOT / 'reports/w1196_motor_dyno_20261109/analysis.json'
    report = json.loads(path.read_text())
    points = [s['highest_power_consistent_torque_point'] for s in report['sources']]
    # All three sweeps support approximately the existing 5.8 Nm cap around
    # 10.4 rad/s. Use the lowest of these speeds as a conservative anchor.
    knee_small = min(p['omega_rad_s'] for p in points)
    ratio = 48.0 / 10.0
    groups = {}
    for name, cap, speed, knee in [('large', 26., 6., knee_small/ratio),
                                   ('small', 5.8, 29., knee_small)]:
        stall = cap/(1-knee/speed)
        assert 0 < knee < speed and stall > cap
        groups[name] = dict(effort_limit=cap, velocity_limit=speed,
            saturation_effort=stall, constant_torque_to_rad_s=knee,
            previous_saturation_effort=cap)
    return dict(format='w1196_v8_dyno_candidate_v1', groups=groups,
        source_analysis_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_points=points, reduction_ratio=ratio, gearbox_efficiency_ratio_assumed=1.,
        full_envelope_measured=False, high_speed_falloff='linear to unchanged 6/29 rad/s endpoints; unmeasured assumption',
        reverse_quadrant='official DCMotor mirrored four-quadrant assumption; reverse dyno not measured',
        pd_unchanged=True, effort_caps_unchanged=True, speed_endpoints_unchanged=True,
        interpretation='saturation_effort is the extrapolated DC line intercept, not the allowed peak output torque',
        selection_uses_robot_holdout=False)


def bounds(spec, velocity):
    """Scalar form of IsaacLab DCMotor._clip_effort, including braking quadrants."""
    cap, speed, stall = (spec[k] for k in ('effort_limit','velocity_limit','saturation_effort'))
    vmax = speed*(1+cap/stall)
    v = max(-vmax, min(vmax, velocity))
    return max(-cap, stall*(-1-v/speed)), min(cap, stall*(1-v/speed))


if __name__ == '__main__':
    c = candidate()
    for g in c['groups'].values():
        cap, knee, speed = g['effort_limit'], g['constant_torque_to_rad_s'], g['velocity_limit']
        assert abs(bounds(g, 0)[1]-cap) < 1e-9
        assert abs(bounds(g, knee)[1]-cap) < 1e-9
        assert abs(bounds(g, speed)[1]) < 1e-9
        for v in [-2*speed, -speed, -knee, 0, knee, speed, 2*speed]:
            lo,hi=bounds(g,v);other=bounds(g,-v)
            assert -cap-1e-9 <= lo <= hi+1e-9 <= cap+1e-9
            assert abs(lo+other[1]) < 1e-9 and abs(hi+other[0]) < 1e-9
    print(json.dumps(c, indent=2))
