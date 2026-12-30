"""Durable weighted R1 frequency cross-validation in one GPU context."""
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];REPORT=ROOT/'reports/w1196_v8_20261109'
CONTROL=REPORT/'r1_weighted_cv/control';CONTROL.mkdir(parents=True,exist_ok=False)
state=dict(status='starting',supervisor_pid=os.getpid(),
    supervisor_start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),started_epoch=time.time(),
    bounds=[3,6],iterations=60,population_per_bound=12,holdout_trajectories_opened=False)
def save():
    state['updated_epoch']=time.time();p=CONTROL/'status.json';t=p.with_suffix('.tmp')
    t.write_text(json.dumps(state,indent=2)+'\n');t.replace(p)
sources=[ROOT/'tools/w1196_v8'/n for n in ['fit_r1_weighted_cv.py','r1_supplement_data.py','recording_prefix.py','weighted_cv_pipeline.py']]
sources+=list((ROOT/'tools/w1196_pace').glob('*.py'))
sources+=[REPORT/'all12_refit/pace_parameters.json',REPORT/'r1_weighted_dataset_visc6/manifest.json']
hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(CONTROL/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
environment={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
try:
    assert json.loads((REPORT/'baseline_stop.json').read_text())['process_gone']
    assert json.loads((REPORT/'r1_batched_fit_stop.json').read_text())['processes_gone']
    for phase,pop in [('selfcheck',2),('fitting',12)]:
        assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
        out=CONTROL.parent/phase;log=CONTROL/(phase+'.log')
        argv=[sys.executable,'-u',str(ROOT/'tools/w1196_v8/fit_r1_weighted_cv.py'),
            '--manifest',str(REPORT/'r1_weighted_dataset_visc6/manifest.json'),
            '--output',str(out),'--population',str(pop),'--iterations','60','--headless','--device','cuda:0']
        if phase=='selfcheck':argv+=['--self-check']
        with log.open('x') as stream:
            child=subprocess.Popen(argv,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state.update(status='running',phase=phase,pid=child.pid,argv=argv,log=str(log),output=str(out),
                process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]);save()
            while child.poll() is None:
                for filename,key in [('progress.json','progress'),('replay_state.json','replay')]:
                    if (out/filename).exists():state[key]=json.loads((out/filename).read_text())
                save();time.sleep(5)
        assert child.returncode==0 and not (out/'failure.json').exists(),(phase,child.returncode)
        result=json.loads((out/'completed.json').read_text())
        assert result.get('passed') if phase=='selfcheck' else result['completed']
        state[phase+'_result']=result;save()
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    state.update(status='complete_review_required',phase='parameters_frozen_holdout_deferred',finished_epoch=time.time());save()
except BaseException:
    state.update(status='failed',error=traceback.format_exc());save();raise
