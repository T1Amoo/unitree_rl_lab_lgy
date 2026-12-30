"""Behavioral tests requiring only torch/numpy, not a running simulator."""
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from types import ModuleType
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
ROBOT=ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_humoslope'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


hm=module('hs_math_test',ROBOT/'math_utils.py')
transfer=module('hs_transfer_test',ROOT/'tools/humoslope/transfer.py')
evaluation=module('hs_eval_test',ROOT/'tools/humoslope/evaluation.py')
calibrate=module('hs_cal_test',ROOT/'tools/humoslope/calibrate.py')
shape=module('hs_shape_test',ROBOT/'terrain_shape.py')
# Load the two pure symmetry modules without triggering the task registry/Isaac.
for name in ('hs_testrobots','hs_testrobots.w1196_v2','hs_testrobots.w1196_v2.mdp','hs_testrobots.w1196_humoslope'):
    package=ModuleType(name);package.__path__=[];sys.modules[name]=package
module('hs_testrobots.w1196_v2.mdp.symmetry',ROBOT.parent/'w1196_v2/mdp/symmetry.py')
symmetry=module('hs_testrobots.w1196_humoslope.symmetry',ROBOT/'symmetry.py')
sys.path.insert(0,str(ROOT/'tools/humoslope'))
entry=module('hs_entry_test',ROOT/'tools/humoslope/run.py')


def plane(slope,bank=0.,batch=1):
    yy,xx=torch.meshgrid(torch.linspace(-.5,.5,11),torch.linspace(-.8,.8,17),indexing='ij')
    zz=math.tan(math.radians(slope))*xx+math.tan(math.radians(bank))*yy
    return torch.stack((xx,yy,zz),-1).reshape(1,187,3).repeat(batch,1,1)


@pytest.mark.parametrize('slope',[-15,-5,0,5,15])
def test_pca_formula_and_translation_invariance(slope):
    points=plane(slope,3)
    p=hm.fit_plane(points);q=hm.fit_plane(points+torch.tensor([4.,8.,30.]))
    torch.testing.assert_close(p.normal,q.normal,atol=2e-5,rtol=2e-5)
    assert p.slope.item()==pytest.approx(math.radians(slope),abs=1e-6)
    assert p.bank.item()==pytest.approx(math.radians(3),abs=1e-6)
    torch.testing.assert_close(p.descriptor(),torch.tensor([[math.radians(slope),math.radians(3),
        math.radians(abs(slope)),float(slope>2),float(slope< -2)]]),atol=1e-6,rtol=1e-6)


def test_invalid_and_collinear_points_do_not_make_nan():
    points=torch.full((2,187,3),float('inf'))
    points[0,:2]=0;points[1,:,0]=torch.arange(187);points[1,:,1:]=0
    p=hm.fit_plane(points)
    assert not p.valid.any();assert torch.isfinite(p.descriptor()).all()
    assert torch.equal(p.normal,torch.tensor([[0.,0.,1.],[0.,0.,1.]]))


def test_motion_gate_reverse_and_sideways():
    p=hm.fit_plane(plane(10,5,batch=5))
    grade,moving=hm.motion_grade(p.normal,torch.tensor([[.3,0,0],[-.3,0,0],[0,.3,0],[0,-.3,0],[0,0,1.]]))
    torch.testing.assert_close(torch.rad2deg(grade),torch.tensor([10.,-10.,5.,-5.,0.]),atol=1e-5,rtol=1e-5)
    assert moving.tolist()==[True,True,True,True,False]


def test_scan_mirror_and_plane_preservation():
    p=plane(10,5)[...,2]
    a=hm.compress_scan(p).reshape(1,7,7)
    b=hm.compress_scan(p.reshape(1,11,17).flip(1).flatten(1)).reshape(1,7,7)
    torch.testing.assert_close(a.flip(1),b)
    assert a[0,3,3].item()==pytest.approx(0.,abs=1e-7)


def test_zmp_dominant_normal_and_no_contact():
    feet=torch.tensor([[[-.1,0.,0.],[.1,0.,0.]]])
    normals=torch.tensor([[[0.,0.,1.],[-.5,0.,.8660254]]])
    forces=torch.tensor([[[0.,0.,100.],[0.,0.,50.]]])
    com=torch.tensor([[0.,0.,.4]])
    reward,d,valid,anchor=hm.slope_zmp(com,torch.zeros_like(com),feet,normals,forces)
    # Dominant left normal horizontal => intersection at x=0, not blended plane.
    assert d.item()==pytest.approx(1/30,abs=1e-6)
    assert reward.item()==pytest.approx(math.exp(-(1/30)/.04),rel=1e-5)
    empty=hm.slope_zmp(com,torch.zeros_like(com),feet,normals,forces*0)
    assert not empty[2].any() and empty[0].item()==0
    freefall=hm.slope_zmp(com,torch.tensor([[0.,0.,-9.81]]),feet,normals,forces)
    assert freefall[0].item()==0 and torch.isfinite(freefall[1]).all()


def test_no_motion_no_progress_no_power_cannot_earn_propulsion():
    power=torch.ones(4,2)
    reward=hm.power_prior(power,power,torch.ones(4)*.2,
        torch.tensor([False,True,True,True]),torch.tensor([1.,0.,-1.,1.]),torch.zeros(4))
    assert reward[:3].sum()==0 and reward[3]>.0
    assert hm.power_prior(power*0,power*0,torch.ones(4)*.2,torch.ones(4).bool(),
                          torch.ones(4),torch.zeros(4)).sum()==0
    s=hm.swing_prior(torch.ones(4,2)*.2,torch.ones(4)*.2,torch.ones(4,2).bool(),
                     torch.zeros(4).bool(),torch.ones(4),.1,.5)
    assert s.sum()==0


def test_actor_only_transfer_retains_fresh_critic(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self,n):
            super().__init__();self.actor=torch.nn.Linear(705,12);self.critic=torch.nn.Linear(n,1)
            self.actor_obs_normalizer=torch.nn.Identity();self.std=torch.nn.Parameter(torch.ones(12))
    old=Model(3735);new=Model(1740)
    file=tmp_path/'model.pt';torch.save({'model_state_dict':old.state_dict(),'iter':49500,
        'optimizer_state_dict':{'param_groups':[{'lr':1e-5}],'state':{'old_moments':'must not load'}}},file)
    opt=torch.optim.Adam(new.parameters());runner=SimpleNamespace(alg=SimpleNamespace(policy=new,optimizer=opt),current_learning_iteration=0)
    c=new.critic.weight.clone();receipt=transfer.transfer_actor(runner,file)
    torch.testing.assert_close(new.actor.weight,old.actor.weight)
    torch.testing.assert_close(new.critic.weight,c)
    assert not opt.state and runner.current_learning_iteration==0
    assert receipt['initial_learning_rate']==runner.alg.learning_rate==opt.param_groups[0]['lr']==1e-5
    runner.current_learning_iteration=1
    with pytest.raises(ValueError):transfer.transfer_actor(runner,file)


def test_evaluation_averages_trial_maxima():
    trials=[dict(success=False,max_distance_m=d,elapsed_s=10,velocity_error_sq_sum=1,samples=10) for d in [2,8]]
    r=evaluation.summarize(trials)
    assert r['mean_max_distance_m']==5 and r['success_rate']==0
    assert r['mean_successful_travel_time_s'] is None


def test_calibration_rejects_insufficient_coverage(tmp_path):
    file=tmp_path/'rollout.csv';file.write_text('command_x\n')
    meta={'stage':1,'checkpoint_sha256':'abc','csv_sha256':transfer.sha256(file)}
    with pytest.raises(ValueError):calibrate.fit(file,meta)


@pytest.mark.parametrize('dim',[1665,1740])
def test_critic_mirror_is_involution_and_bank_only_flips(dim):
    perm,sign=symmetry.critic_map(dim,'cpu')
    x=torch.randn(3,dim)
    torch.testing.assert_close((x[:,perm]*sign)[:,perm]*sign,x)
    if dim==1740:
        x[:,1665:]=torch.tensor([.1,.2,.1,1.,0.]*15)
        torch.testing.assert_close((x[:,perm]*sign)[0,1665:1670],torch.tensor([.1,-.2,.1,1.,0.]))
    with pytest.raises(ValueError):symmetry.critic_map(1739,'cpu')


def test_actor_action_mirror_and_critic_grid():
    from tensordict import TensorDict
    obs=TensorDict({'policy':torch.randn(2,705),'critic':torch.randn(2,1740)},batch_size=[2])
    actions=torch.randn(2,12)
    aug,act=symmetry.compute_symmetric_states(obs=obs,actions=actions)
    twice,twice_act=symmetry.compute_symmetric_states(obs=aug[2:],actions=act[2:])
    torch.testing.assert_close(twice['policy'][2:],obs['policy'])
    torch.testing.assert_close(twice_act[2:],actions)


def test_spawn_patch_and_track_continuity():
    x=np.linspace(-1.25,1.25,101);y=np.linspace(-3,3,101)
    assert np.all(shape.track_heights(x,y,.2,bank=.05,roughness=.004)==0)
    x=np.linspace(-6,6,24001)
    z=shape.track_heights(x,0,math.radians(15))
    assert np.max(np.abs(np.diff(z)/np.diff(x)))==pytest.approx(math.tan(math.radians(15)))
    assert z[0]==z[-1]==0 and z.max()==pytest.approx(1.5*math.tan(math.radians(15)))


def test_calibration_synthetic_trend_and_hash(tmp_path):
    import csv
    file=tmp_path/'rollout.csv'
    fields=['command_x','command_y','command_yaw','progress_ratio','tilt_rad','plane_valid',
            'grade_rad','hip_flexion_R','hip_flexion_L','force_R','force_L']
    with file.open('w') as f:
        w=csv.writer(f);w.writerow(fields)
        for degree in (3,7,12):
            for _ in range(40):
                angle=math.radians(degree)
                w.writerow([.3,0,0,.9,.1,1.,angle,.1+.5*angle,0.,0.,100.])
    meta={'stage':1,'checkpoint_sha256':'stage1','pace_sha256':'pace','csv_sha256':transfer.sha256(file),'successful_episodes':3}
    result=calibrate.fit(file,meta)
    assert result['accepted'] and result['selected']['beta1']==pytest.approx(.5)
    assert result['selected']['beta0']==pytest.approx(.1)
    file.write_text(file.read_text()+'\n')
    with pytest.raises(ValueError):calibrate.fit(file,meta)


def stage2_args(tmp_path):
    return SimpleNamespace(output=tmp_path/'output',num_envs=4,steps=16,iterations=1,
        mode='train',stage=2,allow_uncalibrated_smoke=False,checkpoint=None,swing_fit=None,
        pace_package=tmp_path,eval_grade=10,eval_speed=.3,eval_friction=.6)


def test_stage2_rejects_missing_calibration_and_smoke_source(tmp_path,monkeypatch):
    monkeypatch.setattr(entry,'verify_inputs',lambda *args:{'parameters_sha256':'pace'})
    args=stage2_args(tmp_path)
    with pytest.raises(ValueError,match='swing-fit'):entry.preflight(args)
    args.checkpoint=tmp_path/'model.pt';args.checkpoint.write_bytes(b'test checkpoint')
    (tmp_path/'provenance.json').write_text(json.dumps({'parameters_sha256':'pace','humoslope_stage':1,'mode':'smoke'}))
    with pytest.raises(ValueError,match='diagnostic'):entry.preflight(args)


def test_stage2_enforces_exact_calibration_checkpoint(tmp_path,monkeypatch):
    monkeypatch.setattr(entry,'verify_inputs',lambda *args:{'parameters_sha256':'pace'})
    args=stage2_args(tmp_path);args.checkpoint=tmp_path/'model.pt';args.checkpoint.write_bytes(b'test checkpoint')
    (tmp_path/'provenance.json').write_text(json.dumps({'parameters_sha256':'pace','humoslope_stage':1,'mode':'train'}))
    args.swing_fit=tmp_path/'fit.json'
    fit={'schema':'w1196_humoslope_swing_v1','accepted':True,'pace_sha256':'pace',
        'convention':'hip_flexion=-joint_1_rad','checkpoint_sha256':transfer.sha256(args.checkpoint),
        'selected':{'beta0':.1,'beta1':.5}}
    args.swing_fit.write_text(json.dumps(fit))
    entry.preflight(args)
    fit['checkpoint_sha256']='different';args.swing_fit.write_text(json.dumps(fit))
    with pytest.raises(ValueError,match='same Stage-I'):entry.preflight(args)
