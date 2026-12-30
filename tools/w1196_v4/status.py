"""Read fresh identity and progress for V4 or the migrated local V3."""
import argparse
import datetime
import json
from pathlib import Path
import re
p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);a=p.parse_args()
state=json.loads((a.control/'status.json').read_text())
alive=False
if state.get('pid'):
    try:
        proc=Path('/proc')/str(state['pid']);fields=(proc/'stat').read_text().rsplit(') ',1)[1].split()
        alive=(fields[0]!='Z' and fields[19]==state['process_start_ticks'] and
               Path('/proc/sys/kernel/random/boot_id').read_text().strip()==state['boot_id'] and
               (proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')==state['argv'])
    except FileNotFoundError:pass
log=''
if state.get('log') and Path(state['log']).exists():
    with Path(state['log']).open('rb') as f:
        f.seek(max(0,Path(state['log']).stat().st_size-65536));log=f.read().decode(errors='replace')
log=re.sub(r'\x1b\[[0-9;]*m','',log)
matches=re.findall(r'Learning iteration\s+(\d+)/(\d+)',log)
state.update(verified_process_alive=alive,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             iteration=int(matches[-1][0]) if matches else None)
run=Path(state['run'])
for name,key in [('provenance.json','provenance'),('continuation_provenance.json','provenance'),
                 ('standing_gate/latest.json','standing_evaluation'),('failure.json','failure')]:
    if (run/name).exists():state[key]=json.loads((run/name).read_text())
print(json.dumps(state,indent=2))
