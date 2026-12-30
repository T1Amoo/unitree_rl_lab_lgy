"""Admission regression checks runnable without starting Isaac Sim."""
import copy
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/w1196_v8'))
from speed_rules import admitted, CycleMean
import torch

good = dict(stage_updates=1000, episodes_by_mode=[300]*8,
    forward_measured_episodes=300, forward_vx_rmse=.09,
    forward_vy_rmse=.07, forward_yaw_rmse=.2, failure_rate_by_mode=[.01]*8)
assert admitted(good)
for field, value in [
    ('stage_updates',999), ('forward_vx_rmse',.101), ('forward_vy_rmse',.081),
    ('forward_yaw_rmse',.251), ('forward_vx_rmse',float('nan')),
    ('episodes_by_mode',[300]*7+[99]), ('forward_measured_episodes',100),
    ('failure_rate_by_mode',[.01]*7+[.021]),
]:
    case = copy.deepcopy(good)
    case[field] = value
    assert not admitted(case), (field,value)
print('PASS: admit stable evidence; reject insufficient exposure, tracking error, NaN and direction regression')

averager=CycleMean(2,'cpu',steps=30)
for step in range(30):
    error=torch.tensor([[.1,.2*math.sin(step*2*math.pi/30),0.], [.2,0.,0.]])
    mean,ready=averager.update(error,torch.tensor([True,True]))
    assert ready.tolist()==([True,True] if step==29 else [False,False])
torch.testing.assert_close(mean,torch.tensor([[.1,0.,0.],[.2,0.,0.]]),atol=1e-7,rtol=1e-5)
for step in range(29):averager.update(torch.ones(2,3),torch.tensor([True,True]))
averager.reset(torch.tensor([0]))
_,ready=averager.update(torch.ones(2,3),torch.tensor([True,False]))
assert not ready.any() and averager.count.tolist()==[1,0]
print('PASS: full-cycle mean preserves drift, removes periodic sway, clears reset and invalid windows')
