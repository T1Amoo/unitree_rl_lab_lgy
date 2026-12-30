"""Add an operator annotation to a passive walking recording; no robot I/O."""
import argparse
import json
from pathlib import Path
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--recording',type=Path,required=True)
p.add_argument('--label',choices=['unassisted','hand_pressure','released','finished'],required=True)
p.add_argument('--source',default='operator terminal')
a=p.parse_args()
m=json.loads((a.recording/'manifest.json').read_text())
if m['status']!='recording' or m['boot_id']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip():
    raise ValueError('Recording is not active on this boot')
t=time.monotonic()
event=dict(label=a.label,t=t,elapsed=t-m['started_monotonic'],unix=time.time(),source=a.source,
           note='Operator annotation time; physical transition time has unmeasured human/input latency')
with (a.recording/'markers.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
print(json.dumps(event))
