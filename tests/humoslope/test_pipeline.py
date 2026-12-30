"""The unattended transition must reject incomplete, mismatched or invalid evidence."""
import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
import pytest

PATH=Path(__file__).resolve().parents[2]/'tools/humoslope/pipeline.py'
spec=importlib.util.spec_from_file_location('hs_pipeline', PATH)
pipeline=importlib.util.module_from_spec(spec);spec.loader.exec_module(pipeline)


def report(cell):
    return dict(num_trials=32,grade_deg=cell['grade'],profile=cell['profile'],
                command_speed=cell['speed'],friction=.6,success_rate=1.,velocity_rmse_mps=.1,
                mean_max_distance_m=5.25,trials=[dict(joint_rmse_deg=5.,tilt_omega_rms=.3,
                    yaw_tracking_rmse=.1,peak_knee_torque_nm=20.) for _ in range(32)])


def test_cell_rejects_incomplete_nonfinite_and_mismatched_evidence():
    cell=pipeline.cells()[0];good=report(cell)
    assert pipeline.cell_pass(good,cell)
    for key,value in [('num_trials',31),('success_rate',.5),('velocity_rmse_mps',.3),
                      ('mean_max_distance_m',float('nan')),('command_speed',.5),('grade_deg',15)]:
        bad=copy.deepcopy(good);bad[key]=value
        assert not pipeline.cell_pass(bad,cell)
    bad=copy.deepcopy(good);bad['trials'][9]['joint_rmse_deg']=float('nan')
    assert not pipeline.cell_pass(bad,cell)


def test_criteria_cover_flat_and_both_slope_orders_and_fast_forward():
    cells=pipeline.cells()
    for grade in [5,10,15]:
        assert {(c['profile']) for c in cells if c['grade']==grade}=={'ridge','trough'}
    assert any(c['grade']==0 and c['speed']==.5 for c in cells)
    assert any(c['grade']==10 and c['speed']==.5 for c in cells)
    assert all(pipeline.cell_pass(report(c),c) for c in cells)


@pytest.mark.parametrize('calibration_ok',[True,False])
def test_transition_requires_two_passes_and_calibration_and_resumes_paused_child(tmp_path,monkeypatch,calibration_ok):
    obj=pipeline.Pipeline.__new__(pipeline.Pipeline)
    obj.root=tmp_path;obj.a=SimpleNamespace(checkpoint=tmp_path/'source.pt',min_stage1=5000,eval_interval=5000)
    obj.state={'checks':[],'consecutive_passes':0};signals=[];launches=[];ticks=[]
    first=tmp_path/'stage1';first.mkdir()
    second=tmp_path/'stage2';second.mkdir();(second/'completed.json').write_text('{}')
    child=SimpleNamespace(returncode=0,poll=lambda:0 if len(ticks)>2 else None,send_signal=signals.append)
    def launch(stage,checkpoint,fit=None):
        launches.append(stage)
        obj.child=child if stage==1 else SimpleNamespace(poll=lambda:0)
        return first if stage==1 else second
    obj.launch_train=launch;obj.stop_child=lambda:None
    obj.assess=lambda checkpoint,index:dict(iteration=index,passed=True)
    def calibrate(checkpoint,index):
        assert obj.state['consecutive_passes']==2
        if not calibration_ok:raise RuntimeError('Insufficient slope coverage')
        return tmp_path/'fit.json'
    obj.calibrate=calibrate
    def tick(_):
        ticks.append(1)
        assert len(ticks)<=3
        index=min(len(ticks),2)*5000
        path=first/f'model_{index}.pt';path.write_bytes(b'checkpoint')
        os.utime(path,(1.,1.))
        if len(ticks)>2:(first/'completed.json').write_text('{}')
    monkeypatch.setattr(pipeline.time,'sleep',tick)
    monkeypatch.setattr(torch,'load',lambda path,**kw:dict(iter=int(path.stem.split('_')[-1]),model_state_dict={'actor':torch.ones(1)}))
    obj.run()
    assert signals==[pipeline.signal.SIGSTOP,pipeline.signal.SIGCONT]*2
    assert launches==([1,2] if calibration_ok else [1])
    assert obj.state['status']==('complete' if calibration_ok else 'stage1_limit_without_transition')
