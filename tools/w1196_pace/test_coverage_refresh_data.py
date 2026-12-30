import copy

import pytest
import torch

from coverage_refresh_data import FORMAT, validate_manifest
from retest_data import weights
from subset_fit_data import balanced_scores


def manifest():
    order = ['L5', 'L6', 'R1', 'R2', 'R3', 'R4', 'R5']
    m = dict(format=FORMAT, joint_order=order, validation_group=7,
             holdout_used_for_parameter_selection=False, joints={})
    for joint in order:
        roles = {'fit': [], 'validation': []}
        for group, count in enumerate((1, 3, 1, 3, 4, 2, 3), 1):
            for index in range(count):
                name = f'{joint}_{group}_{index}'
                roles['validation' if group == 7 else 'fit'].append(dict(
                    joint=joint, origin='coverage', group=group,
                    file=name, sha256=name, raw_sha256=name))
        m['joints'][joint] = roles
    return m


def test_accepts_new_right_joints_and_equal_group_weights():
    m = manifest()
    validate_manifest(m)
    es = [e for j in m['joint_order'] for e in m['joints'][j]['fit']]
    loss = torch.tensor([[7. if e['group'] == 5 else 1.] for e in es])
    result = balanced_scores(loss, es, joint_order=m['joint_order'])
    torch.testing.assert_close(result, torch.full((7, 1), 2.))


@pytest.mark.parametrize('corruption', ['holdout', 'old_epoch', 'duplicate', 'missing'])
def test_rejects_invalid_record_selection(corruption):
    m = copy.deepcopy(manifest())
    entries = m['joints']['L5']['fit']
    if corruption == 'holdout':
        entries[0] = m['joints']['L5']['validation'][0]
    elif corruption == 'old_epoch':
        entries[0]['origin'] = 'previous'
    elif corruption == 'duplicate':
        entries[0]['raw_sha256'] = m['joints']['L6']['fit'][0]['raw_sha256']
    else:
        entries.pop()
    with pytest.raises(ValueError):
        validate_manifest(m)
