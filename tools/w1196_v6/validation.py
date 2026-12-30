"""Verify the new four-joint fit and the retained eight-joint validation chain."""
import hashlib
import json
from pathlib import Path

EXPECTED_SHA='de96199547b502129835c56311c43f6d3b88679008dff6e62da5c73c37795ad1'
BASELINE_SHA='3cc9067f6c200ccb91f431f85ac75d03cedbaeabacc87f12d54e1ec45260eec0'
REFITTED={'L4','L6','R4','R6'}
NAMES={f'{s}{i}' for s in 'LR' for i in range(1,7)}


def verify_inputs(parameters, validation, baseline_parameters, baseline_validation):
    paths=[Path(p) for p in (parameters,validation,baseline_parameters,baseline_validation)]
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    new,valid,old,prior=[json.loads(p.read_text()) for p in paths]
    assert hashes[0]==EXPECTED_SHA and hashes[2]==BASELINE_SHA, 'Wrong frozen parameter file'
    assert valid['passed'] and not valid.get('diagnostic_only',False)
    assert prior['passed'] and not prior['diagnostic_only']
    assert valid['parameters_sha256']==hashes[0] and prior['parameters_sha256']==hashes[2]
    assert not valid['holdout_used_for_parameter_selection'] and not prior['holdout_used_for_parameter_selection']
    assert set(valid['joints'])==REFITTED and set(new['refitted_joints'])==REFITTED
    assert set(prior['joints'])==NAMES and set(new['joints'])==NAMES and set(old['joints'])==NAMES
    assert new['previous_parameters_sha256']==hashes[2]
    for field in ['model_type','dt','delay_mode','encoder_zero_bias','official_actuator_sha256','fixed_pd']:
        assert new[field]==old[field], field
    assert new['model_type']=='official_pace_dc_v0.2.0' and not new['encoder_zero_bias']
    changed={n for n in NAMES if new['joints'][n]!=old['joints'][n]}
    assert changed==REFITTED, 'Unexpected changed or unchanged joint'
    return dict(parameters_sha256=hashes[0],baseline_parameters_sha256=hashes[2],
        validation_sha256=hashes[1],baseline_validation_sha256=hashes[3],
        refitted_joints=sorted(REFITTED),retained_joints=sorted(NAMES-REFITTED),
        new_validation_scope=valid['passed_scope'],
        retained_validation_scope=prior['passed_scope'],
        full_12_joint_parameter_artifact=True,new_holdout_validates_four_refitted_joints=True,
        other_eight_parameters_unchanged=True,loaded_checkpoint=None,
        walking_hardware_acceptance=False)
