"""Read-only training liveness/metrics monitor. Never silently restarts a run."""
import argparse,json,time,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from w1196_v11.monitor import alive,parse

p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args()
receipt=json.loads((a.report/'launch.json').read_text());run=Path(receipt['run'])
while True:
    live=alive(receipt);log=a.report/'training.log'
    content=''
    if log.exists():
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-1200000));content=f.read().decode(errors='replace')
    rows=parse(content)
    result=dict(updated_epoch=time.time(),process_alive=live,pid=receipt['pid'],
                status='training' if live and rows else 'starting' if live else 'exited',
                latest=rows[-1] if rows else None)
    for name in ['failure.json','completed.json','v10_status.json']:
        path=run/name
        if path.exists():
            try:result[name]=json.loads(path.read_text())
            except json.JSONDecodeError:pass
    if 'failure.json' in result:result['status']='failed'
    if 'completed.json' in result:result['status']='completed'
    (a.report/'monitor_status.json').write_text(json.dumps(result,indent=2)+'\n')
    if not live:
        (a.report/'monitor_exit.json').write_text(json.dumps(result,indent=2)+'\n');break
    time.sleep(30)
