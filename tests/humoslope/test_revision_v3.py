import copy
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/humoslope'))
from evaluation_v3 import assess,cells
from flat_teacher import FlatTeacher


def test_instantaneous_twist_rejected_even_when_cycle_means_cancel():
    cell=cells()[0]
    t=dict(success=True,cycles=20,instant_yaw_tracking_rmse_rps=.2,heading_error_range_deg=5.,
        cycle_velocity_rmse_mps=.06,cycle_yaw_rmse_rps=.01,tilt_rms_deg=3.,tilt_p95_deg=6.,
        contact_slip_mps=.03,joint_rmse_deg=3.)
    r=dict(num_trials=32,trials=[copy.deepcopy(t) for _ in range(32)],command=cell['command'],
        friction=cell['friction'],grade_deg=0,profile='ridge')
    ref=dict(instant_yaw_tracking_rmse_rps=.2,heading_error_range_deg=5.,contact_slip_mps=.03)
    assert assess(r,cell,ref)['passed']
    for trial in r['trials']:trial['instant_yaw_tracking_rmse_rps']=.87
    assert not assess(r,cell,ref)['passed']
    assert not assess(r,cell,None)['passed']
    assert {c['friction'] for c in cells(True)}=={.4,.6,1.}


def test_teacher_uses_flat_rows_and_stays_frozen_after_ppo():
    class Policy(torch.nn.Module):
        state_dependent_std=False
        def __init__(self):
            super().__init__();self.actor=torch.nn.Linear(3,2);self.actor_obs_normalizer=torch.nn.Identity()
        def get_actor_obs(self,x):return x['policy']
    p=Policy();optimizer=torch.optim.Adam(p.parameters(),lr=.01)
    def ppo():
        optimizer.zero_grad();p.actor(torch.ones(2,3)).square().mean().backward();optimizer.step();return {}
    alg=SimpleNamespace(policy=p,optimizer=optimizer,max_grad_norm=1.,act=lambda obs:None,update=ppo)
    teacher=FlatTeacher(alg,lambda:torch.tensor([True,False,True]),samples_per_step=4)
    frozen=copy.deepcopy(teacher.teacher.state_dict())
    obs={'policy':torch.tensor([[1.,2.,3.],[999.,999.,999.],[3.,2.,1.]])}
    with torch.inference_mode():alg.act(obs)
    assert teacher.batch[0].max()<999.
    metrics=alg.update()
    assert metrics['flat_teacher_samples']==2 and metrics['flat_teacher_mse']>0
    for k,v in frozen.items():torch.testing.assert_close(v,teacher.teacher.state_dict()[k],rtol=0,atol=0)
    assert not teacher.batch
    assert all(torch.isfinite(x).all() for x in p.parameters())
