"""Evaluate immutable checkpoint requests while the PPO trainer keeps its own state."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from common import ROOT,atomic_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--directory',type=Path,required=True);p.add_argument('--parent-pid',type=int,required=True)
p.add_argument('--parent-start',required=True);p.add_argument('--device',default='cuda:0')
a=p.parse_args();last=None


def parent_alive():
    try:return (Path('/proc')/str(a.parent_pid)/'stat').read_text().rsplit(') ',1)[1].split()[19]==a.parent_start
    except OSError:return False


while parent_alive():
    try:request=json.loads((a.directory/'request.json').read_text())
    except (OSError,ValueError):time.sleep(1);continue
    key=(request['iteration'],request['checkpoint_sha256'])
    if key==last:time.sleep(1);continue
    last=key
    folder=a.directory/'evaluations'/str(request['iteration']);folder.mkdir(parents=True,exist_ok=True)
    snapshot=folder/'request.json';atomic_json(snapshot,request)
    output=folder/'result.json'
    with (folder/'evaluate.log').open('w') as log:
        result=subprocess.run([sys.executable,str(ROOT/'tools/w1196_v3_progress/evaluate_gate.py'),
                               '--request',str(snapshot),'--output',str(output),'--headless','--device',a.device],
                               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode==0 and output.exists():
        report=json.loads(output.read_text())
    else:
        report={**request,'status':'error','returncode':result.returncode,'stand_3s_pass_fraction':0.}
    atomic_json(a.directory/'latest.json',report)
    print(json.dumps({'iteration':request['iteration'],'status':report['status'],
                      'pass_fraction':report.get('stand_3s_pass_fraction',0.)}),flush=True)
