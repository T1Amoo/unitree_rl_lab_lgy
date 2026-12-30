"""PACE model metadata must not become a second plant model on the real robot."""
import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from rl_real_py.deployment_config import load_settings, validate_actuators, check_multi_pd
from rl_real_py.policy_runtime import Policy

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'deploy/policies/w1196_walk_v4_17000'


def test_v4_uses_original_pd_and_direct_targets_without_added_delay():
    cfg, _, _ = load_settings(ROOT/'deploy/rl_real_py/configs/common.yaml')
    cfg['inference_backend'] = 'torch'
    cfg['tasks'] = {'walk': str(RUN), 'crouch': None, 'rise': None}
    check_multi_pd(cfg)
    policy = Policy(cfg, RUN, ROOT)
    assert not hasattr(policy, 'command_delay')
    policy._target_from_action(np.zeros(12, np.float32))
    action = np.linspace(-1, 1, 12, dtype=np.float32)
    expected = (policy.action_offset + action*policy.action_scale)[policy.sim2real]
    # The very first target must change for L4/R4/L5/R5 as well; those joints
    # have identified latency in simulation, not a software queue on hardware.
    np.testing.assert_array_equal(policy._target_from_action(action), expected)
    np.testing.assert_array_equal(policy._target_from_action(action), expected)
    assert policy.step_dt == .02 and policy.pub_dt == .005


@pytest.mark.parametrize('change', ['gain', 'friction', 'delay', 'bias', 'torque'])
def test_pace_does_not_weaken_contract_checks(change):
    dep = yaml.safe_load((RUN/'params/deploy.yaml').read_text())
    validate_actuators(dep, pace_parameters=RUN/'pace_parameters.json')
    dep = copy.deepcopy(dep)
    if change == 'gain': dep['stiffness'][0] = 200.
    if change == 'friction': dep['friction'][0] += .01
    if change == 'delay': dep['command_delay_steps']['joint_R4'] += 1
    if change == 'bias': dep['encoder_zero_bias'] = True
    if change == 'torque': dep['actuators']['legs']['effort_limit_sim'][0] = 30.
    with pytest.raises(ValueError):
        validate_actuators(dep, pace_parameters=RUN/'pace_parameters.json')


def test_parameter_hash_mismatch_is_rejected(tmp_path):
    dep = yaml.safe_load((RUN/'params/deploy.yaml').read_text())
    path = tmp_path/'pace_parameters.json'
    path.write_bytes((RUN/'pace_parameters.json').read_bytes()+b' ')
    with pytest.raises(ValueError, match='hash'):
        validate_actuators(dep, pace_parameters=path)
