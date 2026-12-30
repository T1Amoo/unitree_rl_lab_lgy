"""Run one authorized continuation after the identified predecessor finishes.

Never interrupts a training process; a lock prevents duplicate queue workers.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


def write(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def same_process(identity):
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=identity['boot_id']:
        raise RuntimeError('Host boot changed; predecessor identity must be reacquired')
    p=Path('/proc')/str(identity['pid'])
    try:
        stat=p.joinpath('stat').read_text().rsplit(') ',1)[1].split()
        return (stat[0]!='Z' and stat[19]==identity['start_ticks']
                and p.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')==identity['argv'])
    except FileNotFoundError:
        return False


def inspect_checkpoint(path, expected):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=False)
    assert payload['iter']==expected
    assert payload['optimizer_state_dict']['state']
    assert all(torch.isfinite(v).all() for v in payload['model_state_dict'].values())
    stage=payload['infos']['speed_curriculum']
    assert stage['stage'] in (0,1,2)
    assert stage['forward_max']==(.5,.55,.6)[stage['stage']]
    return dict(checkpoint=str(path),iteration=expected,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),curriculum=stage)


def main(plan_path):
    plan=json.loads(plan_path.read_text());directory=plan_path.parent
    lock=(directory/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status_path=directory/'status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('state') in ('started','complete','child_failed'):
        raise RuntimeError('Continuation already launched; inspect its identity before starting another worker')
    state=dict(worker_pid=os.getpid(),target_iteration=plan['target_iteration'],
        predecessor_run=plan['predecessor']['run'],next_run=plan['next_run'])
    def update(**kwargs):
        state.update(kwargs,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write(status_path,state)
    try:
        update(state='waiting',predecessor_pid=plan['predecessor']['pid'])
        while same_process(plan['predecessor']):
            update(state='waiting')
            time.sleep(30)
        previous=Path(plan['predecessor']['run'])
        completed=json.loads((previous/'completed.json').read_text())
        expected=plan['predecessor']['last_update']
        assert completed['finite_model'] and completed['iteration']==expected
        checkpoint=previous/f'model_{expected}.pt'
        verified=inspect_checkpoint(checkpoint,expected)
        assert plan['target_iteration']>expected
        for name,digest in plan['source_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, 'Queued code changed: '+name
        assert not Path(plan['next_run']).exists(), 'Output exists; refusing duplicate continuation'
        args=list(plan['predecessor']['argv'])
        for key,value in [('--checkpoint',str(checkpoint)),('--max_iterations',str(plan['target_iteration']+1)),
                          ('--output',plan['next_run'])]:
            args[args.index(key)+1]=value
        for key,name in [('parameters','pace_parameters.json'),('validation','pace_replay_validation.json'),('selection','pace_selection.json')]:
            args[args.index('--'+key)+1]=str(previous/name)
        env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y',
             'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        update(state='checkpoint_verified',source=verified,command=args)
        with (directory/'training.log').open('x') as log:
            child=subprocess.Popen(args,cwd=plan['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        proc=Path('/proc')/str(child.pid)
        launch=dict(pid=child.pid,argv=args,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            start_ticks=proc.joinpath('stat').read_text().rsplit(') ',1)[1].split()[19],
            run=plan['next_run'],log=str(directory/'training.log'),last_update=plan['target_iteration'],
            first_update=expected+1,num_envs=plan['predecessor']['num_envs'],source_checkpoint=verified)
        write(directory/'launch.json',launch)
        update(state='started',training_pid=child.pid)
        result=child.wait()
        if result:raise RuntimeError(f'Continuation exited with code {result}')
        final=Path(plan['next_run'])/f"model_{plan['target_iteration']}.pt"
        verified=inspect_checkpoint(final,plan['target_iteration'])
        update(state='complete',final_checkpoint=verified)
    except BaseException:
        update(state='error',error=traceback.format_exc())
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    main(parser.parse_args().plan.resolve())
