"""Durable single-GPU queue for twelve offline joint fits and held-out checks."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from protocol import ROOT, NAMES, contract


def save(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--population', type=int, default=32)
    p.add_argument('--iterations', type=int, default=40)
    a = p.parse_args(); a.output = a.output.resolve(); a.manifest = a.manifest.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    order = ['L6','R6','L5','R5','L4','R4','L3','R3','L2','R2','L1','R1']
    source = Path(__file__).resolve().parent
    sources = [source/n for n in ('isaac_fit_multi.py','fit_batch_data.py','fit_all.py','protocol.py',
                                 'replay_support.py','dataset.py','plot.py')]
    source_hashes = {str(f):digest(f) for f in sources}
    (a.output/'source_snapshot').mkdir()
    for f in sources:
        shutil.copy2(f, a.output/'source_snapshot'/f.name)
    original_contract = contract()
    save(a.output/'run.json', dict(pid=os.getpid(), python=sys.executable, order=order,
        population=a.population, iterations=a.iterations, manifest=str(a.manifest),
        manifest_sha256=digest(a.manifest), source_hashes=source_hashes, contract=original_contract,
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'), training_or_hardware_modified=False))
    state = dict(status='starting', order=order, completed=[], current=None, failed=None, started_epoch=time.time())
    summaries = []
    try:
        for joint in order:
            if contract() != original_contract or any(digest(f) != h for f, h in source_hashes.items()):
                raise RuntimeError('Fitting source/model/actuator contract changed while queue was running')
            out = a.output/joint
            state.update(status='running', current=joint, updated_epoch=time.time())
            save(a.output/'queue_status.json', state)
            cmd = [sys.executable, '-u', str(source/'isaac_fit_multi.py'), '--manifest', str(a.manifest),
                   '--joint', joint, '--output', str(out), '--population', str(a.population),
                   '--iterations', str(a.iterations), '--headless', '--device', 'cuda:0']
            print(f'[queue] Starting {joint}: {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
            with (a.output/(joint+'.log')).open('w') as log:
                child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                state['child_pid'] = child.pid; save(a.output/'queue_status.json', state)
                code = child.wait()
            # Isaac Kit may swallow Python exceptions and exit zero: artifacts are mandatory.
            if code or (out/'failure.json').exists() or not (out/'result.json').is_file():
                raise RuntimeError(f'{joint} did not complete; exit={code}; inspect {a.output/(joint+".log")}')
            result = json.loads((out/'result.json').read_text())
            if result.get('active_joint') != joint or not result.get('validation_is_held_out'):
                raise RuntimeError('Missing independent validation for '+joint)
            selected = out/'selected_parameters.json'
            if digest(selected) != result['frozen_parameters_sha256']:
                raise RuntimeError('Parameters changed after independent validation')
            validation = next(r for r in result['records'] if r['role'] == 'validation')
            summaries.append(dict(joint=joint, fit_before=result['baseline_fit_rmse_rad'],
                fit_after=result['fitted_fit_rmse_rad'], validation_before=validation['baseline_rmse_rad'],
                validation_after=validation['fitted_rmse_rad'], validation_base_motion_flag=not validation['quality']['fixed_base_accepted']))
            save(a.output/'summary.json', summaries)
            with (a.output/'summary.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
            state['completed'].append(joint); state['child_pid'] = None; save(a.output/'queue_status.json', state)
        # Aggregate candidates for review only. Each joint was fit with other joints nominal;
        # this file is deliberately not a robot/training configuration.
        candidates = {}
        for joint in NAMES:
            chosen = json.loads((a.output/joint/'selected_parameters.json').read_text())
            v = chosen['parameters']; index = NAMES.index(joint)
            candidates[joint] = dict(armature=v[index], viscous_friction=v[12+index],
                static_dynamic_friction=v[24+index], command_delay_steps=int(v[48]),
                command_delay_seconds=int(v[48])*.005, encoder_bias=0.)
        save(a.output/'candidate_parameters.json', dict(joints=candidates, training_or_hardware_modified=False,
            combined_parameter_validation_required=True, contract_hashes=original_contract['hashes']))
        state.update(status='complete', current=None, updated_epoch=time.time())
    except BaseException:
        state.update(status='failed', failed=state['current'], error=traceback.format_exc(), updated_epoch=time.time())
        save(a.output/'queue_status.json', state)
        raise
    save(a.output/'queue_status.json', state)


if __name__ == '__main__':
    main()
