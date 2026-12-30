"""Immutable, role-checked recordings and equal-recording PACE scoring."""
import hashlib
import json
from pathlib import Path

import torch
from dataset import check_dataset_use
from protocol import DT, NAMES
from replay_support import replay_inputs


def load_recordings(manifest_path, joint, role, current_contract):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest['format'] != 'w1196_pace_joint_batch_v1' or manifest['contract'] != current_contract:
        raise ValueError('Dataset manifest differs from the original actuator/model contract')
    entries = manifest['joints'][joint][role]
    expected = list(range(1, 7)) if role == 'fit' else [7]
    if [e['group'] for e in entries] != expected:
        raise ValueError('Expected six fitting groups or the independent seventh group')
    # Check every file/raw hash across the manifest, including across roles/joints.
    for field in ('sha256', 'raw_sha256'):
        hashes = [e[field] for item in manifest['joints'].values()
                  for records in item.values() for e in records]
        if len(hashes) != len(set(hashes)):
            raise ValueError('Duplicate recording or fitting/validation leakage: ' + field)
    records = []
    for entry in entries:
        path = (manifest_path.parent / entry['file']).resolve()
        if not path.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError('Recording outside dataset directory')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Changed recording: ' + str(path))
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data['contract'] != current_contract or data['joint_names'] != NAMES or data['active_joint'] != joint:
            raise ValueError('Recording identity/contract mismatch')
        if data.get('source') != 'real_robot' or data.get('dataset_use') != role:
            raise ValueError('Expected converted real robot data with explicit use')
        check_dataset_use(data, 'fit' if role == 'fit' else 'validate')
        if data['quality']['raw_sha256'] != entry['raw_sha256']:
            raise ValueError('Raw provenance mismatch')
        count = len(data['time'])
        for key in ('dof_pos', 'dof_vel', 'des_dof_pos'):
            if data[key].shape != (count, 12) or not torch.isfinite(data[key]).all():
                raise ValueError('Invalid recording tensor: ' + key)
        if count < 2 or not torch.isfinite(data['time']).all() or not torch.allclose(
                torch.diff(data['time']).double(), torch.full((count-1,), DT, dtype=torch.float64), atol=1e-7, rtol=0):
            raise ValueError('Recording must have a uniform 200 Hz time base')
        quat = torch.tensor(data['base_quaternion'])
        if quat.shape != (4,) or not torch.isfinite(quat).all() or abs(float(quat.norm())-1) > 1e-4:
            raise ValueError('Invalid base quaternion')
        replay_inputs(data)  # Validate reviewed real/simulation support mapping.
        records.append((entry, data))
    return records


def equal_recording_mse(trajectory, measured, lengths, joint):
    """[clip, candidate, time, joint] -> [candidate], [clip, candidate].

    Padding is excluded before averaging, and each independent recording receives
    the same weight. There is no state transfer between recording boundaries.
    """
    per_clip = torch.stack([
        (trajectory[i, :, :int(n), joint] - measured[i, :int(n), joint]).square().mean(dim=1)
        for i, n in enumerate(lengths)
    ])
    return per_clip.mean(dim=0), per_clip


def pack_recordings(records, device, diagnostic_samples=None):
    mapped = [replay_inputs(d) for _, d in records]
    lengths = [len(d['time']) for _, d in records]
    starts = [0] * len(records)
    if diagnostic_samples is not None:
        starts = [800] * len(records)  # Active excitation, not the initial hold.
        lengths = [diagnostic_samples] * len(records)
    count = max(lengths)
    targets = torch.empty((len(records), count, 12), device=device)
    measured = torch.empty_like(targets)
    initial, velocity = [], []
    for i, ((_, data), (target, q0, dq0), start, n) in enumerate(zip(records, mapped, starts, lengths)):
        t = torch.as_tensor(target[start:start+n], device=device)
        q = data['dof_pos'][start:start+n].to(device)
        targets[i, :n] = t; targets[i, n:] = t[-1]
        measured[i, :n] = q; measured[i, n:] = q[-1]
        if start:
            sliced = dict(data)
            for key in ('dof_pos', 'dof_vel', 'des_dof_pos'):
                sliced[key] = data[key][start:start+n]
            _, q0, dq0 = replay_inputs(sliced)
        initial.append(torch.as_tensor(q0)); velocity.append(torch.as_tensor(dq0))
    return dict(target=targets, measured=measured, lengths=lengths,
                initial=torch.stack(initial).to(device), velocity=torch.stack(velocity).to(device),
                quaternion=torch.tensor([d['base_quaternion'] for _, d in records], device=device))
