"""Durable all-twelve-joint refit under the frozen dyno-constrained candidate curve."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196_pace'))
from composed_fit_data import build
from retest_data import digest,write
from curve_spec import candidate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=ROOT/'reports/w1196_v8_20261109')
    p.add_argument('--iterations',type=int,default=60)
    p.add_argument('--population',type=int,default=12)
    a=p.parse_args()
    control=a.report/'all12_refit_pipeline';control.mkdir(parents=True,exist_ok=False)
    dataset=a.report/'all12_dataset'
    fit=a.report/'all12_refit'
    previous=ROOT/'reports/w1196_pace_full_20261109/official_fit/pace_parameters.json'
    assert digest(previous)=='dd5d55e2f6906a0a642b230275690d0f6620a9220d62b8c5ef2659779dac2568'
    envelope=control/'candidate_envelope.json';write(envelope,candidate())
    assert json.loads(envelope.read_text())==json.loads((a.report/'curve_only_replay/candidate_envelope.json').read_text())
    sources=[ROOT/'tools/w1196_pace'/name for name in ['fit_official_subset.py','composed_fit_data.py',
        'subset_fit_data.py','coverage_refresh_data.py','fit_batch_data.py','replay_support.py','retest_data.py','dataset.py','protocol.py']]
    sources += [ROOT/'tools/w1196_v8'/name for name in ['curve_spec.py','refit_pipeline.py']]
    sources += [ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5/body_env_cfg.py',previous]
    snapshots=control/'source_snapshot';snapshots.mkdir()
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sources}
    write(control/'source_sha256.json',hashes)
    for path in sources:
        dest=snapshots/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    state=dict(status='preparing',phase='dataset',supervisor_pid=os.getpid(),
        supervisor_start_ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19],
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),started_epoch=time.time(),
        fit=str(fit),dataset=str(dataset),previous=str(previous),previous_sha256=digest(previous),
        torque_speed_envelope=str(envelope),torque_speed_envelope_sha256=digest(envelope),
        population=a.population,iterations=a.iterations,all_twelve_searched=True,
        selection_uses_groups=[1,2,3,4,5,6],validation_group=7,
        hardware_or_training_modified=False,cloud_baseline_stop_issued=False)
    def save():
        state['updated_epoch']=time.time();write(control/'status.json',state)
    save()
    try:
        m=build(dataset)
        state.update(joints=m['joint_order'],fit_records=223,validation_records=46,manifest_sha256=digest(dataset/'manifest.json'))
        env={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1',
             'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        for phase,population in [('selfcheck',2),('fitting',a.population)]:
            assert all(digest(ROOT/path)==sha for path,sha in hashes.items())
            output=a.report/('all12_refit_selfcheck' if phase=='selfcheck' else 'all12_refit')
            argv=[sys.executable,'-u',str(ROOT/'tools/w1196_pace/fit_official_subset.py'),
                '--manifest',str(dataset/'manifest.json'),'--previous',str(previous),'--envelope',str(envelope),
                '--output',str(output),'--population',str(population),'--iterations',str(a.iterations),
                '--headless','--device','cuda:0']
            if phase=='selfcheck':argv.append('--self-check')
            log=control/(phase+'.log')
            state.update(status='running',phase=phase,argv=argv,output=str(output),log=str(log),num_envs=223*population)
            with log.open('x') as stream:
                child=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
                state.update(pid=child.pid,process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()[19]);save()
                while child.poll() is None:
                    for name,key in [('progress.json','progress'),('replay_state.json','replay')]:
                        if (output/name).exists():state[key]=json.loads((output/name).read_text())
                    save();time.sleep(5)
            if child.returncode or (output/'failure.json').exists() or not (output/'completed.json').exists():
                raise RuntimeError(f'{phase} failed: {child.returncode}; {log}')
            result=json.loads((output/'completed.json').read_text())
            if phase=='selfcheck':assert result['passed']
            state[phase+'_result']=result;save()
        assert all(digest(ROOT/path)==sha for path,sha in hashes.items())
        params=json.loads((fit/'pace_parameters.json').read_text())
        assert params['refitted_joints']==m['joint_order'] and params['torque_speed_envelope_sha256']==digest(envelope)
        assert not params['holdout_used_for_parameter_selection']
        state.update(status='complete_review_required',phase='fit_and_group7_validation_complete',finished_epoch=time.time())
        save()
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());save();raise


if __name__=='__main__':main()
