"""Supervise the authorized fresh 4096-env V3 run and preserve process identity."""
import datetime
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from common import ROOT,atomic_json,source_fingerprint


def main():
    assert Path(sys.prefix).name=='biped' and sys.version.split()[0]=='3.11.18'
    versions={n:metadata.version(n) for n in ('isaacsim','isaaclab','isaaclab-rl','torch','rsl-rl-lib')}
    assert versions=={'isaacsim':'5.1.0.0','isaaclab':'0.54.2','isaaclab-rl':'0.4.7','torch':'2.7.0+cu128','rsl-rl-lib':'3.1.2'}
    report=ROOT/'reports/w1196_v3_progress_20261105'
    assert json.loads((report/'validation.json').read_text())['status']=='PASS'
    assert json.loads((report/'smoke_result.json').read_text())['passed']
    control=ROOT/'logs/w1196_v3_progress_control_20261105';control.mkdir(exist_ok=False)
    argv=[sys.executable,'tools/w1196_v3_progress/train.py','--num_envs','4096','--seed','42',
          '--max_iterations','50000','--run_name','v3_progress_scratch_seed42','--eval_interval','500',
          '--headless','--device','cuda:0']
    state={'status':'starting','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'argv':argv,'cwd':str(ROOT),
           'num_envs':4096,'target_updates':50000,'initialization':'random','loaded_checkpoint':None,
           'source_id':source_fingerprint()[0],'packages':versions,'log':str(control/'train.log')}
    atomic_json(control/'launch.json',state)
    env={**os.environ,'PYTHONUNBUFFERED':'1','OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y'}
    with (control/'train.log').open('x') as log:
        proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(status='running',pid=proc.pid,process_start_ticks=Path(f'/proc/{proc.pid}/stat').read_text().rsplit(') ',1)[1].split()[19])
        atomic_json(control/'status.json',state);code=proc.wait()
    state.update(status='completed' if code==0 else 'failed',return_code=code,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic_json(control/'status.json',state);raise SystemExit(code)


if __name__=='__main__':main()
