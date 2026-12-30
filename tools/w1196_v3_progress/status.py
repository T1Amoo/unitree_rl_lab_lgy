"""Fresh process identity, actual iteration and independent standing evaluation."""
import datetime
import json
from pathlib import Path
import re
from common import ROOT

control=ROOT/'logs/w1196_v3_progress_control_20261105'
state=json.loads((control/'status.json').read_text());proc=Path('/proc')/str(state['pid'])
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();alive=False
if proc.exists():
    fields=(proc/'stat').read_text().rsplit(') ',1)[1].split()
    alive=(boot==state['boot_id'] and fields[19]==state['process_start_ticks'] and fields[0]!='Z'
           and (proc/'cmdline').read_bytes().decode().strip('\0').split('\0')==state['argv'])
log=re.sub(r'\x1b\[[0-9;]*m','',(control/'train.log').read_text(errors='replace'))
match=re.search(r'V3 scratch run: (.+)',log);run=Path(match[1]) if match else None
iterations=re.findall(r'Learning iteration\s+(\d+)/(\d+)',log)
metrics={}
for line in log.split('Learning iteration')[-1].splitlines():
    if ':' not in line:continue
    key,value=line.strip().split(':',1)
    try:metrics[key]=float(value.strip())
    except ValueError:
        if key in ('Iteration time','Time elapsed','ETA'):metrics[key]=value.strip()
result={**state,'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'verified_process_alive':alive,'iteration':int(iterations[-1][0]) if iterations else None,'run':str(run),'metrics':metrics}
if run:
    ckpts=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
    result['latest_checkpoint']=str(ckpts[-1]) if ckpts else None
    for file,key in [('scratch_provenance.json','provenance'),('standing_gate/latest.json','standing_evaluation'),('runtime.json','runtime')]:
        if (run/file).exists():result[key]=json.loads((run/file).read_text())
print(json.dumps(result,indent=2))
