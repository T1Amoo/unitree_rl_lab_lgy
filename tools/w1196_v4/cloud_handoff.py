"""Freeze a complete V3 checkpoint; stop only its freshly verified trainer on request."""
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','stop'])
p.add_argument('--output',type=Path,required=True);a=p.parse_args()


def identity(s):
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=s['boot_id']:return False
    try:
        proc=Path('/proc')/str(s['pid']);f=(proc/'stat').read_text().rsplit(') ',1)[1].split()
        return f[0]!='Z' and f[19]==s['process_start_ticks'] and (proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')==s['argv']
    except FileNotFoundError:return False


if a.mode=='prepare':
    a.output.mkdir(parents=True,exist_ok=False)
    raw=subprocess.check_output([sys.executable,str(ROOT/'tools/w1196_v3_progress/status.py')],cwd=ROOT)
    s=json.loads(raw);assert s['verified_process_alive'] and identity(s)
    run=Path(s['run'])
    # A newly listed model may still be in torch.save(). Choose the newest fully
    # readable archive; retain older checkpoints and never signal before validation.
    candidates=sorted(run.glob('model_*.pt'),key=lambda x:int(x.stem.split('_')[-1]),reverse=True)
    for ckpt in candidates[:3]:
        try:
            blob=ckpt.read_bytes();payload=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
            break
        except (RuntimeError,EOFError,OSError):continue
    else:raise RuntimeError('No complete checkpoint available for handoff')
    assert int(payload['iter'])==int(ckpt.stem.split('_')[-1])
    assert payload['optimizer_state_dict']['state']
    assert all(torch.isfinite(v).all() for v in payload['model_state_dict'].values())
    target=a.output/ckpt.name;target.write_bytes(blob)
    shutil.copytree(run/'params',a.output/'params')
    for name in ('source_hashes.json','frozen_source.tar.gz','scratch_provenance.json'):
        shutil.copy2(run/name,a.output/name)
    iteration=int(payload['iter'])
    level=min(9,(iteration+1)//2000,round(2*s['metrics']['Curriculum/flat_start_terrain/level']))
    record=dict(status='prepared',snapshot=str(target.resolve()),sha256=hashlib.sha256(blob).hexdigest(),
        iteration=iteration,terrain_start_level=level,source_id=s['source_id'],source_status=s,
        prepared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (a.output/'handoff.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)
else:
    record=json.loads((a.output/'handoff.json').read_text());s=record['source_status']
    assert not (a.output/'stopped.json').exists(),'Stop action already consumed'
    assert identity(s),'Trainer identity changed; refusing signal'
    assert hashlib.sha256(Path(record['snapshot']).read_bytes()).hexdigest()==record['sha256']
    os.kill(s['pid'],signal.SIGINT)
    for _ in range(40):
        if not identity(s):break
        time.sleep(.5)
    if identity(s):raise RuntimeError('Trainer did not exit after SIGINT; inspect before further action')
    result=dict(status='stopped_for_local_v3_and_cloud_v4',source_pid=s['pid'],boot_id=s['boot_id'],
        checkpoint=str(record['snapshot']),checkpoint_sha256=record['sha256'],iteration=record['iteration'],
        stopped_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (a.output/'stopped.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
