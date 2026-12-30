"""Run one immutable training specification under tmux and record fresh identity."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
p.add_argument('--check-only',action='store_true');a=p.parse_args()
spec=json.loads(a.spec.read_text());root=Path(spec['cwd']);control=Path(spec['control'])
if a.check_only:
    for relative,expected in spec['source_sha256'].items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=expected:raise ValueError('Changed source: '+relative)
    print(json.dumps({'passed':True,'files':len(spec['source_sha256'])}));sys.exit(0)
control.mkdir(parents=True,exist_ok=False)
state={**spec,'status':'starting','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'spec_sha256':hashlib.sha256(a.spec.read_bytes()).hexdigest()}


def save():
    temp=control/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(control/'status.json')


save()
try:
    for relative,expected in spec['source_sha256'].items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=expected:raise ValueError('Changed source: '+relative)
    env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1',
         'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    state['log']=str(control/'train.log')
    with (control/'train.log').open('x') as log:
        child=subprocess.Popen(spec['argv'],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        state.update(status='running',pid=child.pid,process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()[19])
        save();code=child.wait()
    done=Path(spec['run'])/'completed.json';failed=Path(spec['run'])/'failure.json'
    state.update(status='completed' if code==0 and done.exists() and not failed.exists() else 'failed',returncode=code,
                 ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
except BaseException:
    import traceback
    state.update(status='failed',error=traceback.format_exc());save();raise
