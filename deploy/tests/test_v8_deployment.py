"""A trained V8 plateau is accepted without changing hardware gains or limits."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rl_real_py.deployment_config import validate_actuators
from rl_real_py.policy_runtime import Policy

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'deploy/policies/w1196_walk_v8_12800'


def test_frozen_v8_curve_and_direct_hardware_targets():
    dep = yaml.safe_load((RUN/'params/deploy.yaml').read_text())
    validate_actuators(dep, pace_parameters=RUN/'pace_parameters.json')
    cfg = yaml.safe_load((ROOT/'deploy/rl_real_py/configs/common.yaml').read_text())
    cfg['inference_backend'] = 'torch'
    policy = Policy(cfg, RUN, ROOT)
    assert not hasattr(policy, 'command_delay') and not hasattr(policy, 'dc_motor')
    for action in [np.linspace(-.2,.2,12,dtype=np.float32), np.linspace(.2,-.2,12,dtype=np.float32)]:
        np.testing.assert_array_equal(policy._target_from_action(action),
            (policy.action_offset+action*policy.action_scale)[policy.sim2real])


@pytest.mark.parametrize('change', ['exported_curve', 'group_intercept', 'gain', 'effort', 'speed'])
def test_v8_mismatched_metadata_or_hardware_contract_is_rejected(change):
    dep = yaml.safe_load((RUN/'params/deploy.yaml').read_text())
    if change == 'exported_curve':
        dep['torque_speed_envelope']['groups']['large']['saturation_effort'] += .1
    if change == 'group_intercept': dep['actuators']['L1']['saturation_effort'] = 26.
    if change == 'gain': dep['stiffness'][0] += 1.
    if change == 'effort': dep['actuators']['L1']['effort_limit_sim'][0] += 1.
    if change == 'speed': dep['actuators']['L1']['velocity_limit_sim'][0] += 1.
    with pytest.raises(ValueError):
        validate_actuators(dep, pace_parameters=RUN/'pace_parameters.json')


def test_rehashed_artifact_cannot_raise_physical_output_cap(tmp_path):
    dep = yaml.safe_load((RUN/'params/deploy.yaml').read_text())
    data = json.loads((RUN/'pace_parameters.json').read_text())
    data['torque_speed_envelope']['groups']['large']['effort_limit'] = 30.
    dep['torque_speed_envelope'] = copy.deepcopy(data['torque_speed_envelope'])
    p = tmp_path/'parameters.json';p.write_text(json.dumps(data))
    dep['pace_parameters_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='original output limits'):
        validate_actuators(dep, pace_parameters=p)
