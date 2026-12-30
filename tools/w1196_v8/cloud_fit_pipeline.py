"""Fit both R1 bounds on cloud; all holdout replay is deferred until selection."""
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/w1196_v8_20261109'
CONTROL=REPORT/'r1_cloud_fit/control';CONTROL.mkdir(parents=True,exist_ok=False)
state=dict(status='starting',phase='selfcheck',supervisor_pid=os.getpid(),
    supervisor_start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),started_epoch=time.time(),
    variants={},holdout_trajectories_opened=False,iterations=60,population=12)
def save():
    state['updated_epoch']=time.time();p=CONTROL/'status.json';t=p.with_suffix('.tmp')
    t.write_text(json.dumps(state,indent=2)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[ROOT/'tools/w1196_v8'/n for n in ['fit_r1_supplement.py','r1_supplement_data.py','recording_prefix.py','cloud_fit_pipeline.py']]
sources+=list((ROOT/'tools/w1196_pace').glob('*.py'))
sources+=[REPORT/'all12_refit/pace_parameters.json',REPORT/'all12_refit_pipeline/candidate_envelope.json']
hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
(CONTROL/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
environment={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
def start(name,bound,population,selfcheck=False):
    assert all(sha(ROOT/p)==h for p,h in hashes.items())
    out=CONTROL.parent/name;log=CONTROL/(name+'.log')
    argv=[sys.executable,'-u',str(ROOT/'tools/w1196_v8/fit_r1_supplement.py'),
        '--manifest',str(REPORT/f'r1_weighted_dataset_visc{bound}/manifest.json'),
        '--previous',str(REPORT/'all12_refit/pace_parameters.json'),
        '--envelope',str(REPORT/'all12_refit_pipeline/candidate_envelope.json'),
        '--output',str(out),'--population',str(population),'--iterations','60',
        '--fit-only','--headless','--device','cuda:0']
    if selfcheck:argv+=['--self-check']
    stream=log.open('x');child=subprocess.Popen(argv,cwd=ROOT,env=environment,
        stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
    stream.close();state['variants'][name]=dict(status='running',pid=child.pid,argv=argv,output=str(out),log=str(log),
        start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]);save()
    return child,out
def completed(name,child,out):
    assert child.returncode==0,(name,child.returncode)
    assert (out/'completed.json').exists() and not (out/'failure.json').exists(),name
    result=json.loads((out/'completed.json').read_text())
    assert result.get('passed') if name=='selfcheck' else result['fit_completed'] and result['validation_deferred']
    state['variants'][name].update(status='complete',result=result);save()
try:
    assert json.loads((REPORT/'baseline_stop.json').read_text())['process_gone']
    save();child,out=start('selfcheck',6,2,True)
    while child.poll() is None:time.sleep(3)
    completed('selfcheck',child,out)
    state['phase']='both_bounds_fitting';save()
    running={f'visc{b}':start(f'visc{b}',b,12) for b in [3,6]}
    while running:
        for name,(child,out) in list(running.items()):
            for filename,key in [('progress.json','progress'),('replay_state.json','replay')]:
                if (out/filename).exists():state['variants'][name][key]=json.loads((out/filename).read_text())
            if child.poll() is not None:completed(name,child,out);del running[name]
        save()
        if running:time.sleep(5)
    assert all(sha(ROOT/p)==h for p,h in hashes.items())
    state.update(status='complete_review_required',phase='parameters_frozen_holdout_deferred',finished_epoch=time.time());save()
except BaseException:
    state.update(status='failed',error=traceback.format_exc());save();raise
