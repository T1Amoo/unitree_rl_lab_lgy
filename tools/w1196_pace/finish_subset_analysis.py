"""Finish local analysis when the supervised fit completes; never operate hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('control','manifest','fit','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[2]
    program=Path(__file__).with_name('analyze_subset_fit.py')
    source_hash=hashlib.sha256(program.read_bytes()).hexdigest()
    status_path=a.control/'analysis_status.json';started=time.time()
    def save(status,**kw):
        tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(status=status,started_epoch=started,
            updated_epoch=time.time(),analysis_source_sha256=source_hash,hardware_or_training_modified=False,**kw),indent=2)+'\n');tmp.replace(status_path)
    try:
        state=json.loads((a.control/'status.json').read_text())
        identity=(state['supervisor_pid'],state['boot_id'],state['started_epoch'])
        save('waiting_for_fit',supervisor_identity=identity)
        while True:
            state=json.loads((a.control/'status.json').read_text())
            if identity!=(state['supervisor_pid'],state['boot_id'],state['started_epoch']):raise RuntimeError('Fit supervisor identity changed')
            if Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=state['boot_id']:raise RuntimeError('Machine rebooted')
            if state['status']=='complete_review_required':break
            if state['status']=='failed':raise RuntimeError('Fit supervisor reported failure')
            if not Path(f"/proc/{state['supervisor_pid']}").exists():raise RuntimeError('Fit supervisor disappeared')
            if time.time()-state['updated_epoch']>180:raise RuntimeError('Fit supervisor heartbeat stale')
            time.sleep(15)
        if hashlib.sha256(program.read_bytes()).hexdigest()!=source_hash:raise RuntimeError('Analysis source changed while waiting')
        save('analyzing')
        argv=[sys.executable,str(program),'--manifest',str(a.manifest),'--fit',str(a.fit),'--output',str(a.output)]
        with (a.control/'analysis.log').open('x') as log:
            subprocess.run(argv,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((a.output/'completed.json').read_text());assert result['passed']
        save('complete',result=result,report=str(a.output/'README.md'))
    except BaseException:
        save('failed',error=traceback.format_exc());raise


if __name__=='__main__':main()
