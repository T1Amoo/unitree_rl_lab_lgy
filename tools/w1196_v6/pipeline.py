"""Launch V6 smoke validation then a fresh 4096-environment training run."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/w1196_v6_delay_bias_20261106'
CONTROL=REPORT/'pipeline'
CONTROL.mkdir(parents=True,exist_ok=False)
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d_%H-%M-%S')
fit=ROOT/'reports/w1196_pace_retest_20261106/official_retest_fit'
old=ROOT/'reports/w1196_v5_20261106/official_fit'
smoke=REPORT/'training_smoke'
run=ROOT/'logs/rsl_rl/w1196_v6_pace_dc'/f'{stamp}_v6_highspeed_refit_delay_bias_seed42'
state=dict(status='starting',phase='parameter_admission',supervisor_pid=os.getpid(),
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    fit=str(fit),run=str(run),num_envs=4096,target_iterations=50000,seed=42)


def save():
    p=CONTROL/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(CONTROL/'status.json')


sources=[]
for relative in ['tools/w1196_v6',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v6',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2',
    'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196']:
    sources.extend((ROOT/relative).rglob('*.py'))
sources += [fit/'pace_parameters.json',fit/'validation.json',old/'pace_parameters.json',old/'validation.json']
hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(CONTROL/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')


def execute(phase,arguments,log,output):
    for relative,sha in hashes.items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==sha,relative
    argv=[sys.executable,*map(str,arguments)]
    state.update(status='running',phase=phase,argv=argv,log=str(log),output=str(output));save()
    env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1',
         'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    with log.open('x') as stream:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        state['pid']=child.pid
        state['process_start_ticks']=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        save();code=child.wait()
    if code or (output/'failure.json').exists() or not (output/'completed.json').exists():
        raise RuntimeError(f'{phase} failed; exit={code}; see {log}')


try:
    from validation import verify_inputs
    assert json.loads((ROOT/'reports/w1196_v6_20261106/v5_stop.json').read_text())['process_gone']
    previous=json.loads((ROOT/'reports/w1196_v6_delay_20261106/pipeline/status.json').read_text())
    assert previous['status']=='stopped_by_user' and previous['ended_utc']
    assert not Path(f'/proc/{previous["pid"]}').exists(), 'Previous delay-only V6 still present'
    state['previous_delay_only_run']=previous['run']
    state['previous_stop_receipt']=previous['stop_receipt']
    state['parameter_admission']=verify_inputs(fit/'pace_parameters.json',fit/'validation.json',old/'pace_parameters.json',old/'validation.json')
    save()
    base=[ROOT/'tools/w1196_v6/train.py','--parameters',fit/'pace_parameters.json','--validation',fit/'validation.json',
          '--baseline-parameters',old/'pace_parameters.json','--baseline-validation',old/'validation.json',
          '--headless','--device','cuda:0']
    execute('v6_training_smoke',base+['--num_envs','32','--max_iterations','2','--output',smoke,'--diagnostic'],CONTROL/'smoke.log',smoke)
    execute('training_v6',base+['--num_envs','4096','--max_iterations','50000','--output',run],CONTROL/'train.log',run)
    state.update(status='complete',phase='training_complete')
except BaseException:
    state.update(status='failed',error=traceback.format_exc());raise
finally:
    state['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
