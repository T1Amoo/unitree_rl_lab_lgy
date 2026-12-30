"""Stop an identified training process after verifying its latest saved checkpoint."""
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import time
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--control', type=Path, required=True)
parser.add_argument('--run', type=Path, required=True)
args = parser.parse_args()
source = json.loads((args.control / 'status.json').read_text())
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert boot == source['boot_id']
pid = source['pid']

def identity():
    try:
        proc = Path('/proc') / str(pid)
        fields = (proc / 'stat').read_text().split(') ', 1)[1].split()
        argv = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        return fields[0] != 'Z' and fields[19] == str(source['process_start_ticks']) and argv == source['argv']
    except (FileNotFoundError, ProcessLookupError):
        return False

assert identity(), 'Training process identity changed'
for checkpoint in sorted(args.run.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[-1]), reverse=True):
    try:
        blob = checkpoint.read_bytes()
        payload = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)
        assert payload['iter'] == int(checkpoint.stem.split('_')[-1])
        assert payload['optimizer_state_dict']['state']
        assert all(torch.isfinite(v).all() for v in payload['model_state_dict'].values())
        break
    except (EOFError, OSError, RuntimeError):
        continue
else:
    raise RuntimeError('No complete checkpoint verified')
record = {'status': 'checkpoint_verified', 'requested_action': 'stop training for systematic diagnosis',
          'boot_id': boot, 'pid': pid, 'process_start_ticks': source['process_start_ticks'],
          'argv': source['argv'], 'checkpoint': str(checkpoint.resolve()), 'iteration': payload['iter'],
          'checkpoint_sha256': hashlib.sha256(blob).hexdigest(), 'checkpoint_bytes': len(blob)}
target = args.control / ('stop_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')
with target.open('x') as stream:
    json.dump(record, stream, indent=2)
assert identity()
os.kill(pid, signal.SIGINT)
for _ in range(120):
    if not identity():
        break
    time.sleep(.25)
assert not identity(), 'SIGINT sent but process still running'
for _ in range(80):
    state = json.loads((args.control / 'status.json').read_text())
    if state.get('ended_utc'):
        break
    time.sleep(.25)
assert state.get('ended_utc'), 'Supervisor has not finalized'
record.update(status='stopped_by_user', stopped_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
target.write_text(json.dumps(record, indent=2) + '\n')
state.update(status='stopped_by_user', stop_receipt=str(target.resolve()), saved_checkpoint=str(checkpoint.resolve()))
(args.control / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
print(json.dumps(record, indent=2))
