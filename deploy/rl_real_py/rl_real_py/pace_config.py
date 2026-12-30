"""Validate frozen training dynamics as metadata; never apply them to hardware."""
import hashlib
import json
import math
from pathlib import Path


def load_pace_parameters(dep, path):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != dep.get('pace_parameters_sha256'):
        raise ValueError('PACE parameter hash does not match the trained model')
    data = json.loads(blob)
    official_dc = data.get('model_type') == 'official_pace_dc_v0.2.0'
    if official_dc and (dep.get('pace_model') != data['model_type'] or
                        dep.get('delay_mode') != 'command' or data.get('delay_mode') != 'command' or
                        data.get('dt') != .005 or data.get('encoder_zero_bias') is not False):
        raise ValueError('Official PACE model/delay contract mismatch')
    validate_torque_speed_envelope(dep, data, official_dc=official_dc)
    names = dep['joint_names']
    if data.get('diagnostic_only', False) or set(data['joints']) != {n.removeprefix('joint_') for n in names}:
        raise ValueError('Expected all twelve formally fitted PACE joints')
    if dep['physics_dt'] != .005:
        raise ValueError('PACE delay was identified at 200 Hz')
    mapping = {'armature': 'armature', 'viscous_friction': 'viscous_friction',
               'friction': 'static_dynamic_friction', 'dynamic_friction': 'static_dynamic_friction'}
    values = {key: [] for key in mapping}
    delays = {}
    for name in names:
        p = data['joints'][name.removeprefix('joint_')]
        for key, field in mapping.items():
            value = p[field]
            lo, hi = ((1e-5, .02 if name.endswith('6') else .2) if key == 'armature'
                      else (0., (3. if key == 'viscous_friction' else 2.) if official_dc
                            else (1.5 if key == 'viscous_friction' else 1.)))
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'Invalid fitted {name} {field}')
            values[key].append(value)
        delay = p['command_delay_steps']
        if isinstance(delay, bool) or not isinstance(delay, int) or not 0 <= delay <= 6:
            raise ValueError(f'Invalid fitted delay for {name}')
        if p['encoder_bias'] != 0. or not math.isclose(p['command_delay_seconds'], delay * .005, abs_tol=1e-12):
            raise ValueError('Unexpected encoder bias or inconsistent delay units')
        delays[name] = delay
    if dep.get('command_delay_steps') != delays:
        raise ValueError('Exported delays do not match the frozen PACE parameters')
    return values, delays


def validate_torque_speed_envelope(dep, data, *, official_dc):
    """Accept the frozen V8 envelope while retaining the original output caps."""
    envelope = data.get('torque_speed_envelope')
    exported = dep.get('torque_speed_envelope')
    if envelope is None and exported is None:
        return  # V5--V7 use the original DC intercepts, checked by the caller.
    if not official_dc or not isinstance(envelope, dict) or exported != envelope:
        raise ValueError('DC envelope differs from the frozen PACE parameter artifact')
    if (envelope.get('format') != 'w1196_v8_dyno_candidate_v1'
            or any(envelope.get(k) is not True for k in
                   ('pd_unchanged', 'effort_caps_unchanged', 'speed_endpoints_unchanged'))
            or envelope.get('full_envelope_measured') is not False
            or set(envelope.get('groups', {})) != {'large', 'small'}):
        raise ValueError('Invalid frozen V8 DC envelope contract')
    for name, effort, speed in [('large', 26., 6.), ('small', 5.8, 29.)]:
        group = envelope['groups'][name]
        if group.get('effort_limit') != effort or group.get('velocity_limit') != speed:
            raise ValueError('V8 DC envelope must retain the original output limits')
        knee, intercept = group.get('constant_torque_to_rad_s'), group.get('saturation_effort')
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (knee, intercept)) or not 0 < knee < speed
                or not math.isclose(intercept, effort/(1-knee/speed), rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError('Invalid V8 DC plateau or line intercept')
