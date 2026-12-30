"""Validate the imported nominal actuator profile without changing hardware PD."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY / 'rl_real_py'))
from rl_real_py.deployment_config import validate_actuators


def baseline():
    return yaml.safe_load((DEPLOY / 'policies/w1196_baseline2_colleague_91600/params/deploy.yaml').read_text())


def test_frozen_colleague_profile_is_accepted():
    validate_actuators(baseline())


@pytest.mark.parametrize('change', ['remove_profile', 'wrong_profile', 'pd', 'delay', 'ankle_dc', 'large_ideal', 'pace'])
def test_profile_cannot_silently_change_the_actuator_contract(change):
    dep = deepcopy(baseline())
    if change == 'remove_profile': dep.pop('actuator_profile')
    elif change == 'wrong_profile': dep['actuator_profile'] = 'unchecked'
    elif change == 'pd': dep['stiffness'][0] = 100.
    elif change == 'delay': dep['actuators']['legs']['delay'] = [0, 5]
    elif change == 'ankle_dc': dep['actuators']['ankle_roll']['torque_model'] = 'dc_motor'
    elif change == 'large_ideal': dep['actuators']['legs']['torque_model'] = 'ideal_pd'
    elif change == 'pace': dep['pace_model'] = 'official_pace_dc_v0.2.0'
    with pytest.raises(ValueError): validate_actuators(dep)


@pytest.mark.parametrize('package', ['w1196_walk_v2_25600', 'w1196_walk_v6_20200'])
def test_existing_v2_and_v6_contracts_still_pass(package):
    run = DEPLOY / 'policies' / package
    dep = yaml.safe_load((run / 'params/deploy.yaml').read_text())
    validate_actuators(dep, pace_parameters=run / 'pace_parameters.json' if dep.get('pace_parameters_sha256') else None)
