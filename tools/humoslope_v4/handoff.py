"""Persistent cloud handoff: freeze V3 model_30000, then train colleague/PACE V4.

PID identities and source hashes are pinned in a reviewed plan. No robot access,
no checkpoint deletion, no implicit resume of a consumed launch.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


def write(path, data):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(pid):
    p=Path('/proc')/str(pid)
    try:
        stat=(p/'stat').read_text().rsplit(') ',1)[1].split()
        return dict(pid=int(pid),start_ticks=stat[19],state=stat[0],
            argv=(p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'))
    except (FileNotFoundError,ProcessLookupError):return None


def alive(record):
    now=identity(record['pid'])
    return bool(now and now['state']!='Z' and now['start_ticks']==record['start_ticks'] and now['argv']==record['argv'])


def wait_identity(pid, argv):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        record=identity(pid)
        if record and record['argv']==argv and record['state']!='Z':return record
        time.sleep(.01)
    raise RuntimeError('New child did not expose the expected process identity')


def send(record, sig):
    if alive(record):os.kill(record['pid'],sig)


def stable_checkpoint(path, iteration, minimum_age=3.):
    path=Path(path)
    if not path.exists() or time.time()-path.stat().st_mtime<minimum_age:return None
    before=(path.stat().st_size,path.stat().st_mtime_ns)
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=False)
    assert payload['iter']==iteration, 'Unexpected checkpoint iteration'
    assert all(torch.isfinite(v).all() for v in payload['model_state_dict'].values())
    sha=digest(path)
    assert before==(path.stat().st_size,path.stat().st_mtime_ns), 'Checkpoint is still being written'
    return dict(path=str(path),iteration=iteration,sha256=sha,bytes=before[0],finite=True)


def export_package(plan, checkpoint, destination):
    destination=Path(destination)
    manifest=destination/'manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text());assert m['checkpoint_sha256']==digest(checkpoint)
        for name,sha in m['files'].items():assert digest(destination/name)==sha
        return m
    subprocess.run([plan['python'],'tools/w1196/export_policy.py','--checkpoint',str(checkpoint),
                    '--output',str(destination)],cwd=plan['root'],stdout=subprocess.DEVNULL,check=True)
    return json.loads(manifest.read_text())


def validate_plan(plan):
    root=Path(plan['root'])
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot_id']
    for name,sha in plan['source_sha256'].items():assert digest(root/name)==sha, name
    assert plan['switch_iteration']==30000
    smoke=Path(plan['smoke'])
    assert json.loads((smoke/'completed.json').read_text())['finite_model']
    transfer=json.loads((smoke/'actor_transfer_verified.json').read_text())
    assert transfer['source_iteration']==91600 and transfer['actor_tensors_bitwise_restored']
    assert transfer['initial_actor_output_max_error']<2e-5
    adaptation=json.loads((smoke/'adaptation_status.json').read_text())
    assert adaptation['actor_updates']>0 and adaptation['actor_max_parameter_change']>0
    assert json.loads((smoke/'colleague_configuration_verified.json').read_text())['terrain_equal']
    assert not (smoke/'failure.json').exists()
    return dict(source_hashes=True,smoke_finite=True,actor_recovery=True,
                critic_warmup_and_actor_release=True,colleague_configuration=True)


class Handoff:
    def __init__(self,plan,report):
        self.plan=plan;self.report=Path(report);self.child=None
        self.state=dict(status='waiting_for_v3_30000',pid=os.getpid(),identity=identity(os.getpid()),
            boot_id=plan['boot_id'],target_iteration=30000,started_epoch=time.time(),
            plan_validation=validate_plan(plan),v3_run=plan['v3_run'],v4_run=plan['v4_run'])
        self.save()

    def save(self,**kwargs):
        self.state.update(kwargs,updated_epoch=time.time());write(self.report/'handoff_status.json',self.state)

    def wait_for_checkpoint(self):
        p=self.plan;checkpoint=Path(p['v3_run'])/'stage1/model_30000.pt'
        while True:
            assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
            assert alive(p['v3_supervisor']), 'V3 supervisor exited before handoff'
            assert alive(p['v3_trainer']), 'V3 trainer exited before handoff'
            found=stable_checkpoint(checkpoint,30000)
            if found:return found
            state=json.loads((Path(p['v3_run'])/'status.json').read_text())
            self.save(latest_v3_iteration=state.get('latest_iteration'),v3_status=state.get('status'))
            time.sleep(5)

    def freeze_and_stop_v3(self,checkpoint):
        p=self.plan;validate_plan(p)
        parent=p['v3_supervisor'];assert alive(parent)
        targets=[parent];frozen=[];stopped=False
        try:
            send(parent,signal.SIGSTOP);frozen.append(parent)
            # The paused supervisor cannot launch another evaluator. Include its
            # existing trainer/evaluators by exact repository/run argv scope.
            for path in Path('/proc').iterdir():
                if not path.name.isdigit():continue
                record=identity(int(path.name))
                if not record or record['state']=='Z':continue
                argv=record['argv']
                if any(x.endswith('/tools/humoslope/run.py') or x=='tools/humoslope/run.py' for x in argv) and any(str(p['v3_run']) in x for x in argv):
                    targets.append(record)
            assert any(x['pid']==p['v3_trainer']['pid'] and alive(p['v3_trainer']) for x in targets)
            for record in targets[1:]:send(record,signal.SIGSTOP);frozen.append(record)
            checked=stable_checkpoint(checkpoint['path'],30000,minimum_age=0)
            assert checked['sha256']==checkpoint['sha256']
            self.save(status='preserving_v3_30000',selected_v3=checked)
            manifest=export_package(p,Path(checked['path']),p['v3_package'])
            receipt=dict(checkpoint=checked,package=p['v3_package'],package_manifest=manifest,
                stopped_processes=targets,deleted_checkpoints=[],boot_id=p['boot_id'])
            write(self.report/'v3_stop_receipt.json',receipt)
            for record in targets:send(record,signal.SIGTERM)
            for record in targets:send(record,signal.SIGCONT)
            deadline=time.monotonic()+20
            while any(alive(x) for x in targets) and time.monotonic()<deadline:time.sleep(.5)
            for record in targets:send(record,signal.SIGKILL)
            deadline=time.monotonic()+5
            while any(alive(x) for x in targets) and time.monotonic()<deadline:time.sleep(.2)
            assert not any(alive(x) for x in targets), 'V3 process did not stop'
            stopped=True
            path=Path(p['v3_run'])/'status.json';old=json.loads(path.read_text())
            old.update(status='stopped_for_humo_v4',selected_checkpoint=checked['path'],
                selected_iteration=30000,selected_sha256=checked['sha256'],successor=p['v4_run'],stopped_epoch=time.time())
            write(path,old);self.save(status='v3_stopped',selected_v3=checked)
        finally:
            if not stopped:
                # Failed packaging/admission must not silently leave V3 paused.
                for record in frozen:send(record,signal.SIGCONT)

    def launch_v4(self):
        p=self.plan;validate_plan(p)
        assert not alive(p['v3_supervisor']) and not alive(p['v3_trainer'])
        assert not Path(p['v4_run']).exists(), 'Refusing to replay an already consumed V4 launch'
        env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y',
             'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        with (self.report/'v4_training.log').open('x') as f:
            self.child=subprocess.Popen(p['v4_argv'],cwd=p['root'],env=env,stdout=f,
                stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        receipt=dict(identity=wait_identity(self.child.pid,p['v4_argv']),argv=p['v4_argv'],run=p['v4_run'],
            boot_id=p['boot_id'],started_epoch=time.time(),source_iteration=91600,
            new_iteration_counter=True,maximum_new_updates=100001,save_interval=100)
        write(self.report/'v4_launch.json',receipt);self.save(status='v4_starting',v4_pid=self.child.pid)

    def evaluate(self,checkpoint,iteration):
        p=self.plan;out=self.report/'evaluations'/f'{iteration:06d}';out.mkdir(parents=True,exist_ok=False)
        package=out/'package';export_package(p,checkpoint,package)
        cells=[('flat03','flat',.3,20),('flat05','flat',.5,20),('ramp03','ramp',.3,30)]
        results={}
        for name,terrain,speed,duration in cells:
            report=out/(name+'.json')
            with (out/(name+'.log')).open('w') as log:
                proc=subprocess.run([p['python'],'tools/w1196/sim2sim.py','--run',str(package),
                    '--headless','--terrain',terrain,'--duration',str(duration),'--vx',str(speed),'--report',str(report)],
                    cwd=p['root'],stdout=log,stderr=subprocess.STDOUT,timeout=180)
            # A simulated fall returns 2 and is evidence, not an infrastructure error.
            if proc.returncode not in (0,2) or not report.exists():raise RuntimeError(f'Evaluation failed: {name}')
            data=json.loads(report.read_text());results[name]={k:data.get(k) for k in
                ('fallen','sim_seconds','finite_state','mean_velocity_yaw_frame','max_world_x','ramp_exit_x')}
        result=dict(iteration=iteration,checkpoint_sha256=digest(checkpoint),results=results,
                    scope='nominal MuJoCo diagnostic only; no physical acceptance; training not paused')
        write(out/'summary.json',result);write(self.report/'latest_evaluation.json',result)

    def monitor(self):
        run=Path(self.plan['v4_run']);last_eval=0
        while self.child.poll() is None:
            files=[x for x in run.glob('model_*.pt') if time.time()-x.stat().st_mtime>5]
            latest=max(files,key=lambda x:int(x.stem.split('_')[-1])) if files else None
            index=int(latest.stem.split('_')[-1]) if latest else -1
            self.save(status='v4_training' if (run/'runtime.json').exists() else 'v4_starting',
                      latest_v4_iteration=index,latest_v4_checkpoint=str(latest) if latest else None)
            candidate=(index//5000)*5000
            if candidate>last_eval:
                checkpoint=run/f'model_{candidate}.pt'
                try:self.evaluate(checkpoint,candidate)
                except Exception:write(self.report/f'evaluation_error_{candidate}.json',dict(error=traceback.format_exc()))
                last_eval=candidate
            time.sleep(20)
        if self.child.returncode!=0 or not (run/'completed.json').exists():
            raise RuntimeError(f'V4 trainer exited {self.child.returncode}; inspect v4_training.log')
        self.save(status='complete',completed=json.loads((run/'completed.json').read_text()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    a=parser.parse_args();plan=json.loads(a.plan.read_text());report=a.plan.parent
    if a.check_only:
        print(json.dumps(validate_plan(plan),indent=2));return
    lock=(report/'handoff.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (report/'v4_launch.json').exists():raise RuntimeError('Launch already consumed; inspect the live trainer')
    obj=Handoff(plan,report)
    try:
        checkpoint=obj.wait_for_checkpoint();obj.freeze_and_stop_v3(checkpoint)
        obj.launch_v4();obj.monitor()
    except BaseException:
        obj.save(status='failed',error=traceback.format_exc());raise


if __name__=='__main__':main()
