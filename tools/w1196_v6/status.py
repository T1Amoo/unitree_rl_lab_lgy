"""Read the current V6 fitting/training phase with verified process identity."""
import argparse
import datetime
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--control',type=Path,default=ROOT/'reports/w1196_v6_delay_bias_20261106/pipeline')
a=p.parse_args();state=json.loads((a.control/'status.json').read_text())
alive=False
try:
    proc=Path('/proc')/str(state['pid']);stat=(proc/'stat').read_text().rsplit(') ',1)[1].split()
    alive=(stat[0]!='Z' and stat[19]==state['process_start_ticks'] and
        Path('/proc/sys/kernel/random/boot_id').read_text().strip()==state['boot_id'] and
        (proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')==state['argv'])
except (KeyError,FileNotFoundError):pass
result={key:state.get(key) for key in ('status','phase','pid','fit','run','num_envs','target_iterations','seed','log','error')}
result['verified_process_alive']=alive
result['checked_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
progress=Path(state['fit'])/'progress.json'
if progress.exists():result['fit_progress']=json.loads(progress.read_text())
if state.get('log'):
    path=Path(state['log'])
    if path.exists():
        with path.open('rb') as stream:
            stream.seek(max(0,path.stat().st_size-65536));log=stream.read().decode(errors='replace')
        matches=re.findall(r'Learning iteration\s+(\d+)/(\d+)',re.sub(r'\x1b\[[0-9;]*m','',log))
        if matches:result['training_iteration']=int(matches[-1][0])
run=Path(state['run'])
if (run/'provenance.json').exists():result['provenance']=json.loads((run/'provenance.json').read_text())
checkpoints=list(run.glob('model_*.pt'))
if checkpoints:result['latest_checkpoint']=str(max(checkpoints,key=lambda p:int(p.stem.split('_')[-1])))
print(json.dumps(result,indent=2))
