"""Six paired lateral trials via common.yaml and the existing deployment entrypoint.

Run only after the operator has authorized motor enable. Never commands motion;
LB+Start/LB+A remain operator actions. B advances only after an actual walk.
"""
import argparse,json,os,signal,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RT=ROOT/'deploy/runtime'
COMMON=ROOT/'deploy/rl_real_py/configs/common.yaml'
BOOT=Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def identity(record):
    assert record['boot_id']==BOOT==Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'Boot changed'
    stat=Path('/proc',str(record['pid']),'stat').read_text().rsplit(') ',1)[1].split()
    assert stat[19]==str(record.get('start_ticks',record.get('process_start_ticks'))),'PID reused'
    return stat[0]!='Z'


def stop(record):
    if identity(record):os.kill(record['pid'],signal.SIGINT)
    for _ in range(200):
        try:
            if not identity(record):return
        except FileNotFoundError:return
        time.sleep(.1)
    raise RuntimeError('Process did not stop')


def pane():
    s=subprocess.check_output(['tmux','capture-pane','-p','-J','-t','w1196_biped:3','-S','-1000'],text=True)
    return s[s.rfind('policy(onnx):'):]


def walk_state(s):
    rows=[l for l in s.splitlines() if l.startswith('[walk]')]
    return rows[-1] if rows else ''


def wait_ready(expected,previous_pid=None):
    for _ in range(300):
        try:
            record=json.loads((RT/'W1196_policy.json').read_text())
            s=pane()
            if (record['pid']!=previous_pid and identity(record) and expected in s
                    and '保持当前姿态' in walk_state(s)):return record
        except (FileNotFoundError,json.JSONDecodeError,AssertionError):pass
        time.sleep(.1)
    raise RuntimeError('Policy did not reach hold-current state; inspect live feedback')


def read_complete_event(stream):
    """Do not consume a record until its terminating newline has been written."""
    position=stream.tell()
    line=stream.readline()
    if not line:
        return None
    if not line.endswith('\n'):
        stream.seek(position)
        return None
    return json.loads(line)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--attach-existing',action='store_true');a=p.parse_args()
    out=a.plan.resolve().parent;plan=json.loads(a.plan.read_text())
    def status(state,**kw):
        payload=dict(state=state,time=time.time(),boot_id=BOOT,**kw)
        tmp=out/'status.tmp';tmp.write_text(json.dumps(payload,indent=2));tmp.replace(out/'status.json')
        print(json.dumps(payload),flush=True)
    recorder=None;current=None
    try:
        assert plan['boot_id']==BOOT,'Prepared on another boot'
        assert a.attach_existing or not (out/'consumed.json').exists(),'Plan already consumed; do not replay'
        assert COMMON.read_bytes()==(out/plan['trials'][0]['config']).read_bytes(),'First trial config changed'
        if a.attach_existing:
            assert not any((ROOT/t['data']).exists() for t in plan['trials']), 'Cannot replay started recordings'
            fresh=wait_ready(plan['trials'][0]['policy'])
            assert '保持当前姿态' in walk_state(pane()), 'Only attach to an idle policy'
            (out/'attach_existing.json').write_text(json.dumps(dict(pid=os.getpid(),time=time.time(),policy=fresh),indent=2))
        else:
            (out/'consumed.json').write_text(json.dumps(dict(pid=os.getpid(),time=time.time(),boot_id=BOOT)))
            with (out/'startup.log').open('w') as f:
                subprocess.run(['./deploy/start_real.sh','--terminal','tmux'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
        current=wait_ready(plan['trials'][0]['policy'])
        for index,trial in enumerate(plan['trials']):
            assert COMMON.read_bytes()==(out/trial['config']).read_bytes()
            original=COMMON.read_bytes();dest=ROOT/trial['data'];assert not dest.exists()
            with (out/(trial['name']+'_record.log')).open('w') as f:
                proc=subprocess.Popen(['./deploy/record_walk.sh','--duration','0','--output',str(dest),
                     '--condition',plan['condition']+'; '+trial['name']],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            for _ in range(150):
                if (dest/'events.jsonl').exists() and (dest/'events.jsonl').stat().st_size>1000:break
                assert proc.poll() is None,'Recorder failed';time.sleep(.1)
            else:raise RuntimeError('Recorder did not receive feedback')
            recorder=json.loads((dest/'manifest.json').read_text())
            assert Path(recorder['policy_run']).name==trial['policy'], 'Wrong policy recorder identity'
            assert recorder['package_manifest']['files']['exported/policy.onnx']==trial['policy_sha256'], 'Wrong ONNX hash'
            subprocess.run(['tmux','rename-window','-t','w1196_biped:3',trial['name']],check=True)
            status('ready_wait_operator',trial=index+1,name=trial['name'],policy=current,
                   model=trial['policy'],onnx_sha256=trial['policy_sha256'],data=str(dest))
            subprocess.run(['tmux','display-message','-d','20000',trial['name']+' READY: LB+START, LB+A, RB for D-pad; B finishes'])
            walked=False;was_b=True;health=None;walk_seen_at=None
            with (dest/'events.jsonl').open() as stream:
                stream.seek(0,2)
                while True:
                    assert identity(current),'Policy exited unexpectedly'
                    assert identity(recorder),'Recorder exited unexpectedly'
                    assert COMMON.read_bytes()==original,'Config changed externally'
                    d=read_complete_event(stream)
                    if d is None:time.sleep(.05);continue
                    if d['kind']=='health':health=d
                    if d['kind']!='joy':continue
                    s=pane();state=walk_state(s)
                    if ' 行走' in state and not walked:
                        walked=True;walk_seen_at=time.monotonic();status('recording_walk',trial=index+1,name=trial['name'],data=str(dest))
                    stops=[l for l in s.splitlines() if '[停止]' in l]
                    if walked and stops and '操作员中断' not in stops[-1]:raise RuntimeError('Fault stop: '+stops[-1])
                    now_b=d['buttons'][1]==1;pressed=now_b and not was_b;was_b=now_b
                    if not (pressed and walked):continue
                    time.sleep(.5);s=pane()
                    assert '停止锁存' in walk_state(s) and '[停止] 操作员中断' in s,'B stop not confirmed'
                    assert health and time.monotonic()-health['t']<1,'Missing fresh motor health'
                    values=health['values'];assert len(values)==48,'Expected all 12 motors'
                    assert max(values[::4])<.2 and all(v==1 for v in values[1::4]),'Unhealthy motor feedback'
                    stop(recorder);recorder=None
                    meta=json.loads((dest/'manifest.json').read_text())
                    assert meta['status']=='complete' and not meta['dropped_by_writer_queue'],'Incomplete recording'
                    (out/(trial['name']+'_complete.json')).write_text(json.dumps(dict(data=str(dest),manifest=meta,time=time.time()),indent=2))
                    break
            if index==len(plan['trials'])-1:
                status('all_trials_complete_policy_stopped_holding',last_data=str(dest));return
            next_trial=plan['trials'][index+1]
            stop(current)
            tmp=COMMON.with_suffix('.tmp');tmp.write_bytes((out/next_trial['config']).read_bytes());tmp.replace(COMMON)
            with (out/(next_trial['name']+'_switch_check.log')).open('w') as f:
                subprocess.run(['./deploy/start_real.sh','--check-only'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)
            subprocess.run(['tmux','respawn-pane','-t','w1196_biped:3'],check=True)
            current=wait_ready(next_trial['policy'],current['pid'])
    except Exception as error:
        # Keep the recorder alive to retain evidence of a fault. Make a stalled
        # sequence visible and stop policy execution instead of leaving it silent.
        requested_stop=False
        if current:
            try:
                if identity(current):
                    subprocess.run(['tmux','send-keys','-t','w1196_biped:3','-l','0'],check=True)
                    requested_stop=True
            except Exception:pass
        subprocess.run(['tmux','display-message','-d','60000',
                        'TEST SEQUENCE FAILED - NO SWITCH: '+str(error)],check=False)
        status('blocked_no_automatic_switch',error=str(error),policy_stop_requested=requested_stop,
               recorder_continues=recorder is not None)
        raise

if __name__=='__main__':main()
