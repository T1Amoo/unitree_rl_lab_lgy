"""Training jitter metadata must preserve nominal fits and direct real targets."""
from pathlib import Path

import pytest
import yaml

from rl_real_py.deployment_config import validate_actuators

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'deploy/policies/w1196_walk_v5_5800'


def randomized_export():
    dep = yaml.safe_load((RUN / 'params/deploy.yaml').read_text())
    dep['command_delay_randomization'] = dict(
        mode='fitted_plus_extra', extra_delay_steps=[0, 4], distribution='discrete_uniform',
        shared_across_joints=True, resample='episode_reset', physics_dt=.005,
        hardware_adds_delay=False,
    )
    for group in dep['actuators'].values():
        group['delay'][1] += 4
    return dep


def test_nominal_and_randomized_exports_accepted():
    nominal = yaml.safe_load((RUN / 'params/deploy.yaml').read_text())
    dep = randomized_export()
    assert dep['command_delay_steps'] == nominal['command_delay_steps']
    for value in (nominal, dep):
        validate_actuators(value, pace_parameters=RUN / 'pace_parameters.json')


@pytest.mark.parametrize('change', ['baseline', 'range', 'units', 'hardware', 'missing_metadata'])
def test_inconsistent_randomized_export_rejected(change):
    dep = randomized_export()
    if change == 'baseline': dep['command_delay_steps']['joint_R4'] += 1
    if change == 'range': next(iter(dep['actuators'].values()))['delay'][1] -= 1
    if change == 'units': dep['command_delay_randomization']['physics_dt'] = .02
    if change == 'hardware': dep['command_delay_randomization']['hardware_adds_delay'] = True
    if change == 'missing_metadata': del dep['command_delay_randomization']
    with pytest.raises(ValueError):
        validate_actuators(dep, pace_parameters=RUN / 'pace_parameters.json')


def grouped_export():
    dep=randomized_export()
    dep['command_delay_randomization'].update(shared_across_joints=False, independent_groups=True,
        groups={'legs':[f'joint_{s}{i}' for s in 'LR' for i in range(1,6)],
                'ankle_roll':['joint_L6','joint_R6']})
    return dep


def test_grouped_training_delays_keep_fitted_nominals_and_no_hardware_delay():
    dep=grouped_export();validate_actuators(dep,pace_parameters=RUN/'pace_parameters.json')
    original=yaml.safe_load((RUN/'params/deploy.yaml').read_text())
    assert dep['command_delay_steps']==original['command_delay_steps']
    assert dep['command_delay_randomization']['hardware_adds_delay'] is False


def test_v14_archive_and_per_joint_profile_keep_the_same_nominal_delays():
    run = ROOT / 'deploy/policies/w1196_v14_marching_42000'
    dep = yaml.safe_load((run / 'params/deploy.yaml').read_text())
    params = run / 'pace_parameters.json'
    validate_actuators(dep, pace_parameters=params)
    contract = dep['command_delay_randomization']
    assert set(contract['groups']) == {'legs', 'ankle_roll'}
    names = dep['joint_names']
    contract['groups'] = {name.removeprefix('joint_'): [name] for name in names}
    validate_actuators(dep, pace_parameters=params)
    contract['groups']['L1'] = ['joint_R1']
    with pytest.raises(ValueError, match='delay contract'):
        validate_actuators(dep, pace_parameters=params)


@pytest.mark.parametrize('change',['missing_group','wrong_joint','shared','not_independent','missing_mode'])
def test_invalid_delay_group_assignment_rejected(change):
    dep=grouped_export();c=dep['command_delay_randomization']
    if change=='missing_group':del c['groups']['ankle_roll']
    if change=='wrong_joint':c['groups']['legs'][0]='joint_L6'
    if change=='shared':c['shared_across_joints']=True
    if change=='not_independent':c['independent_groups']=False
    if change=='missing_mode':del c['shared_across_joints']
    with pytest.raises(ValueError):validate_actuators(dep,pace_parameters=RUN/'pace_parameters.json')


def biased_export():
    dep = randomized_export()
    dep['encoder_zero_bias_randomization'] = dict(
        joints=['joint_L5','joint_R5'], range_rad=[-.05,.05], distribution='uniform',
        independent_per_joint=True, resample='episode_reset', observation='q_physical_plus_bias',
        target='q_encoder_minus_bias', critic='physical_unbiased', pace_internal_encoder_bias=0.,
        hardware_adds_bias=False,
    )
    return dep


def test_paired_training_bias_does_not_require_hardware_compensation():
    dep = biased_export()
    assert dep['encoder_zero_bias'] is False
    validate_actuators(dep, pace_parameters=RUN / 'pace_parameters.json')


@pytest.mark.parametrize('invalid', [None, 'duplicates_j5', 'missing_range', 'mixed_units', 'missing_joint'])
@pytest.mark.parametrize('degrees', [0.5, 1.0])
def test_extended_bias_contract_preserves_old_j5_range(invalid, degrees):
    import math

    dep = biased_export()
    bias = dep['encoder_zero_bias_randomization']
    limit = math.radians(degrees)
    bias['additional_joints'] = [f'joint_{side}{n}' for side in 'LR' for n in (1, 2, 3, 4, 6)]
    bias['additional_range_rad'] = [-limit, limit]
    if invalid is None:
        validate_actuators(dep, pace_parameters=RUN / 'pace_parameters.json')
        return
    if invalid == 'duplicates_j5':
        bias['additional_joints'][0] = 'joint_R5'
    if invalid == 'missing_range':
        del bias['additional_range_rad']
    if invalid == 'mixed_units':
        bias['additional_range_rad'] = [-.5, .5]
    if invalid == 'missing_joint':
        bias['additional_joints'].pop()
    with pytest.raises(ValueError):
        validate_actuators(dep, pace_parameters=RUN / 'pace_parameters.json')


@pytest.mark.parametrize('field,value', [
    ('target','q_encoder_plus_bias'),('pace_internal_encoder_bias',.05),
    ('joints',['joint_L6','joint_R6']),('hardware_adds_bias',True),('range_rad',[-.1,.1]),
])
def test_invalid_paired_bias_is_rejected(field,value):
    dep=biased_export();dep['encoder_zero_bias_randomization'][field]=value
    with pytest.raises(ValueError):
        validate_actuators(dep, pace_parameters=RUN / 'pace_parameters.json')
