"""Verify the frozen V8 parameter/evidence chain, without claiming hardware acceptance."""
import hashlib
import json
import math
from pathlib import Path

NAMES = [f'{side}{j}' for side in 'LR' for j in range(1, 7)]


def verify_inputs(parameters, validation, selection, *, diagnostic=False, paired=False):
    paths = list(map(Path, (parameters, validation, selection)))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    data, valid, chosen = [json.loads(p.read_text()) for p in paths]
    assert chosen.get('accepted_for_diagnostic') if diagnostic else chosen['accepted_for_training']
    assert bool(chosen.get('diagnostic_only')) == diagnostic
    assert chosen['parameters_sha256'] == hashes[0]
    assert chosen['validation_sha256'] == hashes[1]
    assert valid['parameters_sha256'] == hashes[0] and valid['replay_complete']
    assert not chosen['holdout_used_for_parameter_selection']
    assert not valid['holdout_used_for_parameter_selection']
    assert valid['joint_order'] == NAMES and set(data['joints']) == set(NAMES)
    expected_scope = ('v14_paired_pace_scratch' if paired else
                      'v7_with_new_pace_curve_and_parameters_restore_both_symmetry_options')
    assert chosen['training_scope'] == expected_scope
    assert data['model_type'] == 'official_pace_dc_v0.2.0'
    assert data['dt'] == .005 and data['delay_mode'] == 'command' and not data['encoder_zero_bias']
    for name, p in data['joints'].items():
        assert all(math.isfinite(p[k]) and p[k] >= 0 for k in
                   ['armature', 'viscous_friction', 'static_dynamic_friction'])
        assert 0 <= p['command_delay_steps'] <= 6 and int(p['command_delay_steps']) == p['command_delay_steps']
        assert p['encoder_bias'] == 0.
    envelope = data['torque_speed_envelope']
    assert envelope['format'] == 'w1196_v8_dyno_candidate_v1'
    assert envelope['pd_unchanged'] and envelope['effort_caps_unchanged'] and envelope['speed_endpoints_unchanged']
    assert not envelope['full_envelope_measured'] and not envelope['selection_uses_robot_holdout']
    assert envelope['groups']['large']['effort_limit'] == 26.
    assert envelope['groups']['small']['effort_limit'] == 5.8
    assert envelope['groups']['large']['velocity_limit'] == 6.
    assert envelope['groups']['small']['velocity_limit'] == 29.
    if paired:
        assert not diagnostic
        assert set(chosen['paired_training']) == {str(i) for i in range(1, 7)}
        for i in range(1, 7):
            evidence = chosen['paired_training'][str(i)]
            assert evidence['side_weights'] == {'L': .5, 'R': .5}
            counts = evidence['fit_records_per_side']
            assert set(counts) == {'L', 'R'} and all(counts.values())
            left, right = data['joints']['L'+str(i)], data['joints']['R'+str(i)]
            assert left == right == evidence['values'], i
            assert math.isclose(left['command_delay_seconds'], left['command_delay_steps'] * data['dt'])
            assert all(isinstance(n, int) and n > 0 for n in counts.values())
        evaluated = {row['entry']['joint'] for row in valid['records']
                     if math.isfinite(row['refitted_rmse_rad']) and row['entry']['raw_sha256']}
        assert evaluated == set(NAMES)
    return dict(parameters_sha256=hashes[0], validation_sha256=hashes[1], selection_sha256=hashes[2],
                refitted_joints=NAMES, **({'paired_training': chosen['paired_training']} if paired else {'r1_selection': chosen['r1_selection']}),
                holdout_used_for_parameter_selection=False, walking_hardware_acceptance=False,
                limitations=chosen['limitations'], loaded_checkpoint=None)
