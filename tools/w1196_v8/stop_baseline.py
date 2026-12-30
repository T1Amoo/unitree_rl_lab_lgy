"""Preserve a complete colleague checkpoint on cloud and stop the verified baseline."""
import hashlib,json,os,signal,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/w1196_v8_20261109';REPORT.mkdir(parents=True,exist_ok=True)
control=ROOT.parent/'legs_rl_lab/reports/colleague_reproduction_20261109/pipeline/status.json'
state=json.loads(control.read_text());boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert state['status']=='running' and state['boot_id']==boot
receipt=REPORT/'baseline_stop.json'
assert not receipt.exists()
def identity(pid):
    p=Path('/proc')/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return dict(pid=pid,start_ticks=fields[19],argv=(p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'),cwd=str((p/'cwd').resolve()))
    except FileNotFoundError:return None
child=identity(state['pid']);parent=identity(state['supervisor_pid'])
assert child and child['start_ticks']==state['process_start_ticks'] and child['argv']==state['argv']
assert parent and parent['start_ticks']==state['supervisor_start_ticks']
assert parent['argv'][2:]==['tools/reproduction/pipeline.py','--continue-after-smoke']
assert child['cwd']==parent['cwd']==str(ROOT.parent/'legs_rl_lab')
run=Path(state['run']);assert run.parent==ROOT.parent/'legs_rl_lab/logs/rsl_rl/nlegs_body_rough'
saved=None
for path in sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]),reverse=True):
    try:
        d=torch.load(path,map_location='cpu',weights_only=False)
        assert d['iter']==int(path.stem.split('_')[-1])
        assert all(torch.isfinite(v).all() for key in ['actor_state_dict','critic_state_dict'] for v in d[key].values())
        saved=dict(path=str(path),iteration=d['iter'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),finite_actor_critic=True);break
    except Exception:continue
assert saved
(REPORT/'baseline_before_stop.json').write_text(json.dumps(state,indent=2)+'\n')
for process in [parent,child]:
    assert identity(process['pid'])==process
    os.kill(process['pid'],signal.SIGTERM)
    deadline=time.monotonic()+12
    while identity(process['pid'])==process and time.monotonic()<deadline:time.sleep(.2)
    if identity(process['pid'])==process:
        os.kill(process['pid'],signal.SIGKILL);time.sleep(.5)
    assert identity(process['pid']) is None
result=dict(boot_id=boot,processes=[parent,child],retained_checkpoint=saved,process_gone=True,
            stopped_epoch=time.time(),checkpoints_deleted=False,archived_to_local=False)
receipt.write_text(json.dumps(result,indent=2)+'\n')
state.update(status='stopped_by_user',phase='stopped_for_v8',stop_receipt=str(receipt),retained_checkpoint=saved)
tmp=control.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(control)
print(json.dumps(result,indent=2))
