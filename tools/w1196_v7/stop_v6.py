"""Preserve the latest readable V6 checkpoint and stop its verified processes."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import tarfile
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/w1196_v7_20261107'
CONTROL = ROOT / 'reports/w1196_v6_delay_bias_20261106/pipeline'
REPORT.mkdir(parents=True, exist_ok=True)
receipt_path = REPORT / 'v6_stop.json'
if receipt_path.exists():
    raise FileExistsError('Stop receipt already exists; inspect current state before another action')
state = json.loads((CONTROL / 'status.json').read_text())
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert state['status'] == 'running' and boot == state['boot_id']


def identity(pid):
    p = Path('/proc') / str(pid)
    try:
        stat = (p / 'stat').read_text().rsplit(') ', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return {'pid': pid, 'start_ticks': stat[19],
                'argv': (p / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'),
                'exe': str((p / 'exe').resolve())}
    except FileNotFoundError:
        return None


child = identity(state['pid'])
supervisor = identity(state['supervisor_pid'])
assert child and child['start_ticks'] == state['process_start_ticks'] and child['argv'] == state['argv']
assert supervisor and supervisor['argv'][1:] == ['tools/w1196_v6/pipeline.py']
assert str((Path('/proc') / str(supervisor['pid']) / 'cwd').resolve()) == str(ROOT)
assert child['exe'] == supervisor['exe']
run = Path(state['run'])
assert run.parent == ROOT / 'logs/rsl_rl/w1196_v6_pace_dc'
candidates = sorted(run.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[-1]), reverse=True)
checkpoint = None
for path in candidates:
    try:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        assert int(payload['iter']) == int(path.stem.split('_')[-1])
        assert all(torch.isfinite(v).all() for v in payload['model_state_dict'].values())
        checkpoint = {'path': str(path), 'iteration': int(payload['iter']), 'bytes': path.stat().st_size,
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'finite_model': True}
        break
    except Exception:
        continue
assert checkpoint, 'No complete finite V6 checkpoint; leave V6 running'
(REPORT / 'v6_status_before_stop.json').write_text(json.dumps(state, indent=2) + '\n')
source_hashes = json.loads((CONTROL / 'source_sha256.json').read_text())
archive = REPORT / 'v6_sources_before_update.tar.gz'
with tarfile.open(archive, 'x:gz') as tar:
    for relative in sorted(source_hashes):
        tar.add(ROOT / relative, arcname=relative)
    for name in ('status.json', 'source_sha256.json'):
        tar.add(CONTROL / name, arcname=str((CONTROL / name).relative_to(ROOT)))
stopped = []
for proc in (supervisor, child):
    assert identity(proc['pid']) == proc, 'Process identity changed before signal'
    os.kill(proc['pid'], signal.SIGTERM)
    deadline = time.monotonic() + 15
    while identity(proc['pid']) == proc and time.monotonic() < deadline:
        time.sleep(.25)
    if identity(proc['pid']) == proc:
        os.kill(proc['pid'], signal.SIGKILL)
        deadline = time.monotonic() + 5
        while identity(proc['pid']) == proc and time.monotonic() < deadline:
            time.sleep(.1)
    assert identity(proc['pid']) is None, 'Process did not exit'
    stopped.append(proc)
assert hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest() == checkpoint['sha256']
with Path(state['log']).open('rb') as stream:
    stream.seek(max(0, Path(state['log']).stat().st_size - 65536))
    tail = stream.read().decode(errors='replace')
matches = re.findall(r'Learning iteration\s+(\d+)/(\d+)', re.sub(r'\x1b\[[0-9;]*m', '', tail))
receipt = {'boot_id': boot, 'stopped_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'process_gone': True, 'processes': stopped, 'run': str(run),
           'last_logged_iteration': int(matches[-1][0]) if matches else None,
           'retained_checkpoint': checkpoint, 'other_checkpoints_deleted': False,
           'source_archive': str(archive), 'source_archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}
receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
state.update(status='stopped_by_user', phase='stopped_for_v7', ended_utc=receipt['stopped_utc'],
             stop_receipt=str(receipt_path), retained_checkpoint=checkpoint)
tmp = CONTROL / 'status.tmp'
tmp.write_text(json.dumps(state, indent=2) + '\n')
tmp.replace(CONTROL / 'status.json')
print(json.dumps(receipt, indent=2))
