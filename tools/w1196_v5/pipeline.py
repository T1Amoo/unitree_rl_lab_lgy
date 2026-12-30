"""Single-use official PACE fitting, validation, and V5 training handoff."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/w1196_v5_20261106'
CONTROL=REPORT/'pipeline'
CONTROL.mkdir(exist_ok=False)
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d_%H-%M-%S')
fit=REPORT/'official_fit';smoke=REPORT/'fitted_training_smoke'
run=ROOT/'logs/rsl_rl/w1196_v5_pace_dc'/f'{stamp}_v5_official_pace_dc_seed42'
state=dict(status='starting',phase='preflight',supervisor_pid=os.getpid(),
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    fit=str(fit),run=str(run),num_envs=4096,target_iterations=50000,seed=42)


def save():
    tmp=CONTROL/'status.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(CONTROL/'status.json')


sources=[]
for relative in ['tools/w1196_v5','tools/w1196_pace',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2']:
    sources.extend((ROOT/relative).glob('*.py'))
hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(CONTROL/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')


def execute(phase,arguments,log,output):
    for relative,expected in hashes.items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen source changed: '+relative)
    argv=[sys.executable,*map(str,arguments)]
    state.update(status='running',phase=phase,argv=argv,log=str(log),output=str(output))
    save()
    env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1',
         'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    with log.open('x') as stream:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        state['pid']=child.pid;state['process_start_ticks']=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()[19];save()
        code=child.wait()
    if code or (output/'failure.json').exists() or not (output/'completed.json').exists():
        raise RuntimeError(f'{phase} failed; exit={code}; see {log}')


try:
    assert json.loads((REPORT/'fit_selfcheck_v2/self_check.json').read_text())['passed']
    assert json.loads((REPORT/'train_smoke_v2/completed.json').read_text())['finite_model']
    assert json.loads((REPORT/'v4_stop.json').read_text())['process_gone']
    execute('official_actuator_fitting',[ROOT/'tools/w1196_v5/fit_official.py','--manifest',ROOT/'data/w1196_pace/fit_dataset_20261105/manifest.json',
        '--output',fit,'--population','32','--iterations','40','--headless','--device','cuda:0'],CONTROL/'fit.log',fit)
    validation=json.loads((fit/'validation.json').read_text());assert validation['passed']
    state['fit_validation']=validation;save()
    base=[ROOT/'tools/w1196_v5/train.py','--parameters',fit/'pace_parameters.json','--validation',fit/'validation.json',
        '--headless','--device','cuda:0']
    execute('fitted_model_training_smoke',base+['--num_envs','32','--max_iterations','2','--output',smoke,'--diagnostic'],CONTROL/'smoke.log',smoke)
    execute('training_v5',base+['--num_envs','4096','--max_iterations','50000','--output',run],CONTROL/'train.log',run)
    state.update(status='complete',phase='training_complete');save()
except BaseException:
    state.update(status='failed',error=traceback.format_exc());save();raise
