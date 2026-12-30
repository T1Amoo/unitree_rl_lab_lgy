import copy
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/humoslope'))
from revision_v2_math import flat_weight,clearance_loss
from evaluation_v2 import cells,cell_pass


def test_flat_gate_is_direction_independent_and_smooth_with_conservative_fallback():
    angles=torch.deg2rad(torch.tensor([0.,2.,4.,6.,15.]))
    normal=torch.stack((angles.sin(),torch.zeros_like(angles),angles.cos()),-1)
    expected=torch.tensor([1.,1.,.5,0.,0.])
    torch.testing.assert_close(flat_weight(normal,torch.ones(5,dtype=torch.bool)),expected)
    torch.testing.assert_close(flat_weight(normal[:,[1,0,2]],torch.ones(5,dtype=torch.bool)),expected)
    torch.testing.assert_close(flat_weight(normal,torch.zeros(5,dtype=torch.bool)),torch.ones(5))


def test_clearance_has_no_stance_penalty_and_no_reward_for_excess_lifting():
    h=torch.tensor([[0.,0.],[0.,0.],[.04,.04],[.1,.1]])
    phase=torch.tensor([[.1,.4],[.8,.8],[.8,.8],[.8,.8]])
    torch.testing.assert_close(clearance_loss(h,phase),torch.tensor([0.,1.,0.,0.]))


def good_report(cell):
    t=dict(success=True,cycles=20,cycle_velocity_rmse_mps=.05,cycle_yaw_rmse_rps=.1,
           tilt_rms_deg=3.,tilt_p95_deg=6.,mean_clearance_cycle_peak_m=.04,
           clearance_cycle_peak_LR_m=[.04,.04],contact_slip_mps=.03,joint_rmse_deg=3.)
    return dict(schema='humoslope_v2_evaluation',num_trials=32,trials=[copy.deepcopy(t) for _ in range(32)],
                command=cell['command'],grade_deg=cell['grade'],profile=cell['profile'],friction=.6)


def test_gate_rejects_leaning_low_step_and_failures_despite_traversal_success():
    cell=next(c for c in cells() if c['name']=='forward05');report=good_report(cell)
    assert cell_pass(report,cell)
    for field,value in [('tilt_rms_deg',18.),('tilt_p95_deg',26.),('clearance_cycle_peak_LR_m',[.025,.026]),
                        ('cycle_velocity_rmse_mps',.25),('success',False),('cycles',2),('joint_rmse_deg',float('nan'))]:
        bad=copy.deepcopy(report)
        for t in bad['trials']:t[field]=value
        assert not cell_pass(bad,cell),field
    bad=copy.deepcopy(report);bad['num_trials']=31
    assert not cell_pass(bad,cell)


def test_direction_and_slope_coverage():
    c=cells()
    assert len([v for v in c if v['grade']==0])==8
    for grade in [5,10,15]: assert {v['profile'] for v in c if v['grade']==grade}=={'ridge','trough'}
    assert all(cell_pass(good_report(v),v) for v in c)


def test_cycle_window_rejects_partial_old_commands_and_reset_rows():
    from revision_v2_math import CycleProgress
    b=CycleProgress(2,30,'cpu');cmd=torch.tensor([[.5,0,0],[0,.3,0.]])
    for _ in range(29): assert not b.update(cmd,cmd[:,:2]).any()
    torch.testing.assert_close(b.update(cmd,cmd[:,:2]),torch.ones(2))
    b.reset(torch.tensor([0]))
    torch.testing.assert_close(b.update(cmd,cmd[:,:2]),torch.tensor([0.,1.]))
    cmd[1,1]=-.3
    assert not b.update(cmd,cmd[:,:2]).any()
    cmd.zero_()
    assert not b.update(cmd,torch.ones(2,2)).any()
    assert not b.progress.any()


def test_cycle_reward_accepts_natural_sway_but_rejects_stalled_motion():
    from revision_v2_math import CycleProgress
    b=CycleProgress(3,30,'cpu');cmd=torch.tensor([[.3,0,0.]]*3)
    for i in range(30):
        phase=2*math.pi*i/30
        velocity=torch.tensor([[.3+math.sin(phase),1.], [0.,0.], [-.3,0.]])
        score=b.update(cmd,velocity)
    assert score[0]>.999 and score[1]<.11 and score[2]<.001
    torch.testing.assert_close(b.progress,torch.tensor([1.,0.,0.]),atol=1e-6,rtol=1e-6)


def test_quality_failures_warn_continue_and_always_unpause(tmp_path):
    import os,signal
    from types import SimpleNamespace
    from pipeline_v2 import PipelineV2
    obj=PipelineV2.__new__(PipelineV2)
    obj.last_flat_check={1:0,2:0}
    obj.state={'flat_checks':[], 'flat_consecutive_failures':{'1':0,'2':0}, 'consecutive_passes':0}
    signals=[]
    obj.child=SimpleNamespace(send_signal=signals.append,poll=lambda:None)
    obj.save=lambda **kw:None
    obj.assess=lambda *a,**kw:{'passed':False}
    p=tmp_path/'checkpoint.pt';p.touch();os.utime(p,(1,1))
    obj.training_check(p,499,1);assert not signals
    obj.training_check(p,500,1)
    obj.training_check(p,500,1);assert len(signals)==2
    import pytest
    obj.training_check(p,1000,1)
    assert len(obj.state['warnings'])==2
    assert signals==[signal.SIGSTOP,signal.SIGCONT]*2
    assert obj.state['consecutive_passes']==0
    def fail(*a,**kw):raise RuntimeError('evaluation failed')
    obj.assess=fail
    obj.training_check(p,500,2)
    assert 'evaluation failed' in obj.state['flat_checks'][-1]['error']
    assert signals[-1]==signal.SIGCONT


def test_fixed_ramps_are_real_even_at_curriculum_row_zero_and_spawn_stays_flat():
    # Execute the actual mesh functions, without loading the Isaac task registry.
    import ast,importlib.util
    import numpy as np
    import trimesh
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[2]
    terrain=root/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_humoslope'
    spec=importlib.util.spec_from_file_location('fixed_shape',terrain/'terrain_shape.py')
    shape=importlib.util.module_from_spec(spec);spec.loader.exec_module(shape)
    ns={'np':np,'math':math,'trimesh':trimesh,'copy':copy,'track_heights':shape.track_heights}
    for file,name in [(terrain/'terrain.py','compound_track'),(root/'tools/humoslope/revision_v2.py','fixed_grade_track')]:
        tree=ast.parse(file.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns)
    for difficulty in [0.,.1,1.]:
        for sign in [-1.,1.]:
            cfg=SimpleNamespace(size=(12.,6.),min_grade_deg=3.,max_grade_deg=8.,
                profile_sign=sign,bank_deg=0.,roughness=0.,randomize_segments=False,
                ramp_length=1.5,plateau_length=.5)
            meshes,origin=ns['fixed_grade_track'](difficulty,cfg)
            xyz=np.asarray(meshes[0].vertices)-origin
            assert abs(xyz[np.abs(xyz[:,0])<=1.25,2]).max()<1e-8
            center=xyz[np.abs(xyz[:,1])<1e-8]
            center=center[np.argsort(center[:,0])]
            grade=np.degrees(np.arctan(np.abs(np.diff(center[:,2])/np.diff(center[:,0])))).max()
            assert 3.-1e-8 <= grade <= 8.+1e-8


def test_flat_pitch_dead_zone_is_symmetric_and_leaves_normal_gait_unpenalized():
    from revision_v2_math import pitch_excess
    angles=torch.deg2rad(torch.tensor([-10.,-5.,-2.,0.,2.,5.,10.]))
    g=torch.stack((angles.sin(),torch.zeros_like(angles),-angles.cos()),-1)
    torch.testing.assert_close(pitch_excess(g),torch.tensor([1.,0.,0.,0.,0.,0.,1.]),atol=1e-6,rtol=1e-6)


def test_resume_preserves_critic_adam_state_and_starts_next_update(tmp_path):
    from transfer import resume_training
    from types import SimpleNamespace
    model=torch.nn.Linear(2,1);opt=torch.optim.Adam(model.parameters(),lr=2.25e-5)
    model(torch.ones(1,2)).sum().backward();opt.step()
    path=tmp_path/'model_1000.pt'
    torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),iter=1000),path)
    new=torch.nn.Linear(2,1);newopt=torch.optim.Adam(new.parameters(),lr=.001)
    runner=SimpleNamespace(alg=SimpleNamespace(policy=new,optimizer=newopt),device='cpu',current_learning_iteration=0)
    def load(path,**kwargs):
        d=torch.load(path,weights_only=False);new.load_state_dict(d['model_state_dict'])
        newopt.load_state_dict(d['optimizer_state_dict']);runner.current_learning_iteration=d['iter']
    runner.load=load
    result=resume_training(runner,path)
    assert result['model_exact'] and result['optimizer_exact']
    assert runner.current_learning_iteration==1001 and runner.alg.learning_rate==2.25e-5


def test_slope_relaxes_pitch_and_joint_posture_without_relaxing_roll():
    import ast
    from types import SimpleNamespace
    file=Path(__file__).resolve().parents[2]/'tools/humoslope/revision_v2.py'
    s=SimpleNamespace(v2_flat=torch.tensor([1.,.5,0.]),robot=SimpleNamespace(data=SimpleNamespace(root_ang_vel_b=torch.ones(3,3))))
    ns={'terrain_state':lambda env:s,'original':SimpleNamespace(joint_deviation_l1=lambda env,cfg:torch.ones(3))}
    tree=ast.parse(file.read_text())
    for name in ['terrain_angular_velocity','terrain_joint_deviation']:
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns)
    torch.testing.assert_close(ns['terrain_angular_velocity'](None),torch.tensor([2.,1.8,1.6]))
    s.robot.data.root_ang_vel_b[:,1]=0
    torch.testing.assert_close(ns['terrain_angular_velocity'](None),torch.ones(3))
    torch.testing.assert_close(ns['terrain_joint_deviation'](None,None,.5),torch.tensor([1.,.75,.5]))
