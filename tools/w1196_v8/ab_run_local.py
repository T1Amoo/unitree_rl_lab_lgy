"""Run the matched 76600 continuations serially and evaluate every saved point on CPU."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
SOURCE = ROOT / 'logs/rsl_rl/w1196_v8_flat_stand_pose/2026-11-20_from75000_4096_seed42'
PARAMS = ('pace_parameters.json','pace_replay_validation.json','pace_selection.json')
REFERENCE = ROOT / 'reports/w1196_v8_cruise_preserve_20261126'
SHA76600 = '32be3fe803e03b3fcc122df5eaeafd57870c345afd84c61d5fd9fa7a71027588'
TARGET = 77100
ENV = {**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
       'ACCEPT_EULA':'Y','OMNI_KIT_ACCEPT_EULA':'YES','PYTHONUNBUFFERED':'1'}
MEMORY_ERROR = re.compile(r'cuda error.*out of memory|CUDA_ERROR_OUT_OF_MEMORY|CUDA out of memory|'
                          r'outofmemoryerror|failed to allocate.*(?:cuda|device|grow)|'
                          r'(?:cuda|device).*failed to allocate|out of device memory|'
                          r'out of GPU memory|cudaMalloc.*failed', re.IGNORECASE)


def now():
    return datetime.datetime.now().astimezone().isoformat()


def write(destination, data):
    temp = destination.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    temp.replace(destination)


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=12.)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def launch(folder, label, command, env):
    args = list(map(str, command))
    with (folder/(label+'.log')).open('ab') as log:
        p = subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT)
    receipt = dict(pid=p.pid, started=now(), argv=args,
                   ticks=Path('/proc',str(p.pid),'stat').read_text().rsplit(') ',1)[1].split()[19],
                   boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    write(folder/(label+'_process.json'), receipt)
    return p


def control_update_best_effort(report, arm, count):
    # Keep a failed larger initialization reproducible and separate from the final pair.
    base = report/arm
    folder = base/('attempt_'+str(count))
    folder.mkdir(parents=True,exist_ok=False)
    run = ROOT/'logs/rsl_rl/w1196_v8_76600_ab_local'/f'2026-11-26_{arm}_{count}_seed42'
    run.parent.mkdir(parents=True,exist_ok=True)
    if run.exists():
        raise FileExistsError(run)
    train=[sys.executable,'-u',TOOLS/'train.py','--v8-76600-trial',arm,'--flat-only','--checkpoint',SOURCE/'model_76600.pt',
           '--parameters',SOURCE/PARAMS[0],'--validation',SOURCE/PARAMS[1],'--selection',SOURCE/PARAMS[2],
           '--num_envs',count,'--seed',42,'--max_iterations',TARGET+1,'--headless','--device','cuda:0','--output',run]
    p=launch(folder,'training',train,ENV)
    details=dict(arm=arm,num_envs=count,run=str(run),trainer=p.pid,source=SHA76600,
                 target=TARGET,first_update=76601,rollout_samples=count*24,started=now())
    write(report/'status.json',dict(state='initializing',**details))
    log=folder/'training.log'
    def oom():
        return MEMORY_ERROR.search(log.read_text(errors='replace')) is not None
    try:
        while p.poll() is None:
            if oom():
                stop(p)
                break
            if (run/'sampling_trial_verified.json').exists() and (run/'runtime.json').exists():
                # Running the first complete PPO update also exercises the peak update memory.
                if re.search(r'Learning iteration 76601/',log.read_text(errors='replace')):
                    break
            time.sleep(2)
        if p.poll() is not None:
            if arm=='control' and count>2048 and (oom() or p.returncode==-9):
                write(folder/'capacity_failure.json',dict(returncode=p.returncode, detected_oom=oom(),time=now()))
                return None
            raise RuntimeError(f'Trainer exited {p.returncode} during init: {log}')
        checker=[sys.executable,str(TOOLS/'ab_verify_configs.py'),'--run',str(run),'--source-run',str(SOURCE),
                 '--arm',arm,'--expected-envs',str(count),'--output',str(base/'independent_config_check.json')]
        with (folder/'config_check.log').open('w') as logf:
            subprocess.run(checker,stdout=logf,stderr=subprocess.STDOUT,cwd=ROOT,env=ENV,check=True)
        eval_args=[sys.executable,'-u',TOOLS/'ab_evaluate_76600.py','--experiment',report,
                   '--run',run,'--arm',arm,'--reference-report',REFERENCE,'--target',TARGET]
        e=launch(base,'evaluation',eval_args,{**ENV,'CUDA_VISIBLE_DEVICES':''})
        for name in ('training.log','training_process.json'):
            (base/name).symlink_to(folder.name+'/'+name)
        write(report/'status.json',dict(state='training',evaluator=e.pid,**details))
        return p,e,run,folder
    except BaseException:
        stop(p)
        raise


def run_trials(report, preferred):
    if hashlib.sha256((SOURCE/'model_76600.pt').read_bytes()).hexdigest()!=SHA76600:
        raise ValueError('Historical 76600 checksum mismatch')
    report.mkdir(parents=True,exist_ok=True)
    evaluations=[]
    count=preferred
    try:
        for arm in ('control','balanced'):
            result=control_update_best_effort(report,arm,count)
            if result is None:
                count=2048
                result=control_update_best_effort(report,arm,count)
            trainer,evaluator,run,folder=result
            evaluations.append((arm,evaluator))
            if trainer.wait()!=0:
                raise RuntimeError(f'{arm} trainer failed: {folder}/training.log')
            finished=json.loads((run/'completed.json').read_text())
            if finished!={'iteration':TARGET,'finite_model':True} or not (run/f'model_{TARGET}.pt').is_file():
                raise RuntimeError(f'{arm} incomplete: {finished}')
            write(report/arm/'finished.json',dict(finished_at=now(),num_envs=count,training=finished,
                 final_sha256=hashlib.sha256((run/f'model_{TARGET}.pt').read_bytes()).hexdigest()))
        write(report/'status.json',dict(state='finishing_evaluation',num_envs=count,target=TARGET))
        for arm,p in evaluations:
            if p.wait():
                raise RuntimeError(arm+' evaluator failed')
        summary=json.loads((report/'paired_summary.json').read_text())
        rows=summary['matched_by_global_iteration']
        if set(rows)!={str(i) for i in range(76700,TARGET+1,100)} or not all('balanced_minus_control' in v for v in rows.values()):
            raise ValueError('Incomplete A/B comparison grid')
        write(report/'status.json',dict(state='complete',num_envs=count,target=TARGET,
            time=now(),paired_checkpoints=len(rows),candidates=summary['admitted']))
    except BaseException:
        for _,p in evaluations:
            stop(p)
        write(report/'status.json',dict(state='failed',time=now(),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--num-envs',type=int,choices=(2048,4096),default=4096)
    args=p.parse_args()
    args.report.mkdir(parents=True,exist_ok=True)
    with (args.report/'orchestrator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_trials(args.report.resolve(),args.num_envs)
