"""Physical counterexamples and history/gate boundaries, without Isaac or hardware."""
import importlib.util
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
folder=ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v3_progress'
def load(name):
    spec=importlib.util.spec_from_file_location(name,folder/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
m=load('reward_math');g=load('gate');checks=[]
actual=torch.tensor([[.3,0.],[0.,0.],[.3,0.],[-.3,0.]])
desired=torch.tensor([[.3,0.]]).repeat(4,1)
scores=1.5*m.concave_tracking(actual,desired,.3)+.25*actual[:,0]/.3
assert scores[0]>scores[1]>scores[2:].mean()
checks.append('forward > stationary > equal-time zero-net oscillation')
w=m.MotionWindow(torch.zeros(2,3),torch.zeros(2),.02)
cmd=torch.tensor([[.3,0.,0.],[0.,.2,0.]])
course=torch.tensor([True,False]);h=torch.zeros(2);pos=torch.zeros(2,3)
for step in range(1,91):
    pos[:,:2]+=cmd[:,:2]*.02;w.advance(step,pos,h,cmd,course,h)
    x,y=w.velocities();torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
assert w.count.tolist()==[60,60]
checks.append('partial-window denominator and rolling removal')
saved=w.sum_actual.clone();w.advance(90,pos+10,h,cmd,course,h)
assert torch.equal(saved,w.sum_actual)
checks.append('multiple reward reads advance once')
pos[0]+=1000;w.reset(torch.tensor([0]),pos,h)
assert torch.equal(w.sum_actual[1],saved[1]) and w.count.tolist()==[0,60]
pos[:,:2]+=cmd[:,:2]*.02;w.advance(91,pos,h,cmd,course,h)
torch.testing.assert_close(w.velocities()[0],cmd,atol=.002,rtol=1e-5)
checks.append('reset teleport excluded and other environment preserved')
w.reset(torch.arange(2),pos,h);cmd=-cmd
pos[:,:2]+=cmd[:,:2]*.02;w.advance(92,pos,h,cmd,course,h)
torch.testing.assert_close(w.velocities()[0],cmd,atol=.002,rtol=1e-5)
torch.testing.assert_close(w.velocities()[1],cmd)
checks.append('command resample clears old displacement and target')
pos=torch.zeros(1,3);h=torch.tensor([torch.pi/2]);w=m.MotionWindow(pos,h,.02)
cmd=torch.tensor([[.3,0.,.2]]);pos[:,1]=.006
w.advance(1,pos,h+.004,cmd,torch.tensor([False]),h)
torch.testing.assert_close(w.velocities()[0],w.velocities()[1],atol=1e-5,rtol=1e-5)
checks.append('world command integration uses previous heading including turns')
valid={'status':'complete','run_id':'run','source_id':'source','iteration':100,'stand_3s_pass_fraction':1.,
       'action_sampling':'deterministic','observation_noise':True,'standing_envs':32,'duration_s':10.,'checkpoint_sha256':'a'*64}
assert g.validate_gate(valid,'run','source',200)[2]
for changed in ({'run_id':'other'},{'source_id':'other'},{'action_sampling':'stochastic'},
                {'stand_3s_pass_fraction':float('nan')},{'standing_envs':31},{'status':'error'},
                {'checkpoint_sha256':'wrong'},{'observation_noise':False},{'iteration':201}):
    assert not g.validate_gate({**valid,**changed},'run','source',200)[2],changed
assert not g.validate_gate(valid,'run','source',2101)[2]
checks.append('stale, future, wrong-run/source/noise and malformed evaluation rejected')
print(json.dumps({'passed':True,'checks':checks,'counterexample_scores':scores.tolist()},indent=2))
