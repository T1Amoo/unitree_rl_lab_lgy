"""Durable local fitting job; no training or hardware launch on completion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'reports/w1196_pace_subset_20261107'
CONTROL=BASE/'fit_job'
OUTPUT=BASE/'official_subset_fit'
MANIFEST=ROOT/'data/w1196_pace/coverage_subset_dataset_20261107/manifest.json'
PREVIOUS=ROOT/'reports/w1196_pace_retest_20261106/official_retest_fit/pace_parameters.json'


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name,value):
    p=CONTROL/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def main():
    global CONTROL,OUTPUT,MANIFEST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--control',type=Path,default=CONTROL)
    parser.add_argument('--selfcheck',type=Path,default=BASE/'fit_selfcheck/completed.json')
    args=parser.parse_args();CONTROL=args.control.resolve();OUTPUT=args.output.resolve();MANIFEST=args.manifest.resolve()
    assert json.loads(args.selfcheck.read_text())['passed']
    assert json.loads(MANIFEST.with_name('completed.json').read_text())['manifest_sha256']==digest(MANIFEST)
    manifest=json.loads(MANIFEST.read_text());order=manifest['joint_order']
    fit_records=sum(len(manifest['joints'][j]['fit']) for j in order)
    validation_records=sum(len(manifest['joints'][j]['validation']) for j in order)
    assert not OUTPUT.exists()
    CONTROL.mkdir(exist_ok=False);snap=CONTROL/'source_snapshot';snap.mkdir()
    sources=[ROOT/'tools/w1196_pace'/n for n in ('subset_fit_data.py','retest_data.py','fit_official_subset.py','run_subset_fit.py',
        'dataset.py','replay_support.py','fit_batch_data.py','protocol.py','highspeed.py','coverage_campaign.py')]
    sources += [ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5/body_env_cfg.py']
    hashes={str(p):digest(p) for p in sources}
    for p in sources:shutil.copy2(p,snap/p.name)
    save('source_sha256.json',hashes)
    argv=[sys.executable,'-u',str(ROOT/'tools/w1196_pace/fit_official_subset.py'),
          '--manifest',str(MANIFEST),'--previous',str(PREVIOUS),'--output',str(OUTPUT),
          '--population','12','--iterations','60','--headless','--device','cuda:0']
    state=dict(status='starting',supervisor_pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
         started_epoch=time.time(),argv=argv,output=str(OUTPUT),log=str(CONTROL/'fit.log'),
         manifest_sha256=digest(MANIFEST),previous_sha256=digest(PREVIOUS),joint_order=order,
         fit_records=fit_records,validation_records=validation_records,iterations=60,population=12,num_envs=fit_records*12,
         hardware_or_training_modified=False)
    save('status.json',state)
    try:
        env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1',
             'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        with (CONTROL/'fit.log').open('x') as log:
            child=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state.update(status='running',pid=child.pid,
                process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
            save('status.json',state)
            while child.poll() is None:
                state['updated_epoch']=time.time()
                for name,key in [('progress.json','progress'),('replay_state.json','replay')]:
                    if (OUTPUT/name).exists():state[key]=json.loads((OUTPUT/name).read_text())
                save('status.json',state);time.sleep(10)
        if child.returncode or (OUTPUT/'failure.json').exists() or not (OUTPUT/'completed.json').exists():
            raise RuntimeError(f'Fitting failed: exit={child.returncode}; inspect {CONTROL/"fit.log"}')
        if any(digest(p)!=h for p,h in hashes.items()):raise RuntimeError('Sources changed during job')
        result=json.loads((OUTPUT/'completed.json').read_text())
        state.update(status='complete_review_required',result=result,finished_epoch=time.time())
        save('status.json',state)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),updated_epoch=time.time());save('status.json',state);raise


if __name__=='__main__':main()
