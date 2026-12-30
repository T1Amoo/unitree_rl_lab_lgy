"""Latest explicitly selected coverage recordings, without mixing calibration epochs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coverage_campaign import NAMES, DT, contract, fingerprint
from dataset import convert, check_dataset_use
from replay_support import replay_inputs
from retest_data import digest, write, weights, hardware_signature
from subset_fit_data import selected_records

FORMAT = 'w1196_pace_coverage_refresh_v1'


def validate_manifest(m):
    order = m['joint_order']
    if (m['format'] != FORMAT or not order or order != [j for j in NAMES if j in order]
            or set(m['joints']) != set(order)):
        raise ValueError('Invalid refresh scope/order')
    if m['validation_group'] != 7 or m['holdout_used_for_parameter_selection'] is not False:
        raise ValueError('Invalid holdout contract')
    entries = []
    for joint in order:
        for role in ('fit', 'validation'):
            es = m['joints'][joint][role]
            wanted = 14 if role == 'fit' else 3
            groups = set(range(1, 7)) if role == 'fit' else {7}
            if (len(es) != wanted or {e['group'] for e in es} != groups
                    or any(e['joint'] != joint or e['origin'] != 'coverage' for e in es)):
                raise ValueError('Incomplete groups or calibration/holdout mixing')
            if abs(float(weights(es).sum()) - 1) > 1e-12:
                raise ValueError('Invalid scoring weights')
            entries.extend(es)
    for key in ('file', 'sha256', 'raw_sha256'):
        values = [e[key] for e in entries]
        if len(values) != len(set(values)):
            raise ValueError('Duplicate recording or holdout leakage: ' + key)


def load_records(path, joint, role):
    path = Path(path)
    m = json.loads(path.read_text())
    validate_manifest(m)
    result = []
    for e in m['joints'][joint][role]:
        p = (path.parent / e['file']).resolve()
        if not p.is_relative_to(path.parent.resolve()) or digest(p) != e['sha256']:
            raise ValueError('Changed/outside tensor recording')
        d = torch.load(p, map_location='cpu', weights_only=True)
        if (d['source'] != 'real_robot' or d['dataset_use'] != role
                or d['active_joint'] != joint or d['joint_names'] != NAMES
                or d['contract'] != m['source_contracts']['coverage']
                or hardware_signature(d['contract']) != hardware_signature(m['contract'])
                or d['quality']['raw_sha256'] != e['raw_sha256']):
            raise ValueError('Changed recording role, provenance or hardware contract')
        check_dataset_use(d, 'fit' if role == 'fit' else 'validate')
        n = len(d['time'])
        for key in ('dof_pos', 'dof_vel', 'des_dof_pos'):
            if d[key].shape != (n, 12) or not torch.isfinite(d[key]).all():
                raise ValueError('Invalid trajectory tensor')
        if (n < 2 or not torch.isfinite(d['time']).all()
                or not torch.allclose(torch.diff(d['time']).double(),
                                     torch.full((n-1,), DT, dtype=torch.float64), atol=1e-7, rtol=0)):
            raise ValueError('Invalid timebase')
        replay_inputs(d)
        result.append((e, d))
    return result


def build(inventory_path, raw_root, output):
    inventory_path, raw_root, output = map(Path, (inventory_path, raw_root, output))
    inv = json.loads(inventory_path.read_text())
    order = inv['joint_order']
    assert order == [j for j in NAMES if j in order] and set(inv['selected']) == set(order)
    for rel, sha in inv['files_sha256'].items():
        p = (raw_root / rel).resolve()
        if not p.is_relative_to(raw_root.resolve()) or digest(p) != sha:
            raise ValueError('Robot/local raw snapshot mismatch: ' + rel)
    output.mkdir(parents=True, exist_ok=False)
    cfg = contract()
    m = dict(format=FORMAT, joint_order=order, contract=cfg,
             source_contracts={'coverage': cfg}, inventory_sha256=digest(inventory_path),
             plan_sha256=fingerprint(), validation_group=7,
             holdout_used_for_parameter_selection=False,
             weighting='Equal groups 1..6; equal subrecords within each group; duration-normalized MSE',
             selection='Only explicitly selected latest coverage data; old L5 zero and old L6 motor excluded',
             previous_data_retained=True, unchanged_joints=[j for j in NAMES if j not in order],
             base_motion='Fixed-base approximation; recorded body-motion screening retained, no quality reweighting',
             raw_data_edited=False, hardware_or_training_modified=False, acquisition_contexts={}, joints={})
    for joint in order:
        context = raw_root / inv['selected'][joint]['root'] / 'experiment_context_table_pressed.json'
        m['acquisition_contexts'][joint] = json.loads(context.read_text()) if context.exists() else {}
        roles = {'fit': [], 'validation': []}
        m['joints'][joint] = roles
        for name, step, folder, source in selected_records(raw_root, inv, joint):
            d = convert(folder, allow_base_motion=True)
            role = d['dataset_use']
            check_dataset_use(d, 'fit' if role == 'fit' else 'validate')
            if d['contract'] != cfg:
                raise ValueError('Source hardware contract changed: ' + joint)
            for key, value in list(d.items()):
                if isinstance(value, np.ndarray):
                    d[key] = torch.as_tensor(value, dtype=torch.float64 if key == 'time' else torch.float32)
            dest = Path(joint) / role / (name + '.pt')
            (output / dest).parent.mkdir(parents=True, exist_ok=True)
            torch.save(d, output / dest)
            roles[role].append(dict(joint=joint, origin='coverage', name=name,
                group=step['group'], role=step['role'], file=str(dest), sha256=digest(output / dest),
                raw_sha256=d['quality']['raw_sha256'], raw_directory=str(folder),
                manifest_sha256=digest(folder / 'manifest.json'), samples=len(d['time']),
                quality=d['quality'], wave=source['chirp']))
        print('[dataset]', joint, 'fit', len(roles['fit']), 'validation', len(roles['validation']), flush=True)
    validate_manifest(m)
    write(output / 'manifest.json', m)
    for joint in order:
        for role in ('fit', 'validation'):
            load_records(output / 'manifest.json', joint, role)
    write(output / 'completed.json', dict(passed=True, manifest_sha256=digest(output / 'manifest.json'),
        joint_order=order, fit_records=14*len(order), validation_records=3*len(order),
        raw_files_verified=len(inv['files_sha256']), old_calibration_or_motor_data_mixed=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    build(a.inventory, a.raw_root, a.output)
