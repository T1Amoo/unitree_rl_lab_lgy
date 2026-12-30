"""Test phase wrap, flight duration, mirror parity and reward counterexamples."""
import importlib.util
from pathlib import Path
import torch
path=Path(__file__).resolve().parents[2]/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v10/running_math.py'
spec=importlib.util.spec_from_file_location('running_math',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=(torch.arange(10000)[:,None]/10000+torch.tensor([0.,.5]))%1.
duty=torch.full((10000,1),.4)
stance=p<duty
assert abs(float((~stance).all(-1).float().mean())-.2)<.001
force=stance.float()*120.;speed=(~stance).float()*.8
ideal=m.periodic_score(p,duty,force,speed).mean()
standing=m.periodic_score(p,duty,torch.ones_like(force)*60,torch.zeros_like(speed)).mean()
sliding=m.periodic_score(p,duty,force,torch.ones_like(speed)*.8).mean()
wrong=m.periodic_score(p,duty,(~stance).float()*120,stance.float()*.8).mean()
assert ideal>standing and ideal>sliding and ideal>wrong
mirrored=m.periodic_score(p.flip(-1),duty,force.flip(-1),speed.flip(-1))
torch.testing.assert_close(m.periodic_score(p,duty,force,speed),mirrored)
torch.testing.assert_close(m.stance_weight(torch.tensor([[0.,1.]]),torch.tensor([[.4]]))[:,0],m.stance_weight(torch.tensor([[0.,1.]]),torch.tensor([[.4]]))[:,1])
assert torch.isfinite(m.periodic_score(p,duty,force,speed)).all()
torch.testing.assert_close(m.duty_from_command(torch.tensor([[.6,0.,0.],[.0,0.,0.]])),torch.tensor([[.4],[.55]]))
# Counterexamples: fore-aft separation must not hide narrow/crossed foot order.
spec=importlib.util.spec_from_file_location('geometry_math',path.with_name('reward_math.py'))
geometry=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry)
pos=torch.tensor([[[0.,-.125],[0.,.125]],[[0.,-.05],[0.,.05]],
                  [[0.,.125],[0.,-.125]],[[0.,0.],[.3,0.]],
                  [[0.,-.125],[.4,.125]],[[0.,-.025],[0.,.025]]])
forward=torch.tensor([[[1.,0.],[1.,0.]]]*len(pos))
gap=geometry.footprint_gap(pos,forward);width=pos[:,1,1]-pos[:,0,1]
cost=m.foot_width_cost(width)+m.foot_gap_cost(gap)
assert cost[0]==0 and cost[4]==0, 'Normal width and long strides remain free'
assert cost[1]>1 and cost[2]>cost[1] and cost[3]>0 and cost[5]>cost[1]
mirror=pos.flip(1).clone();mirror[...,1]*=-1
mirror_forward=forward.flip(1).clone();mirror_forward[...,1]*=-1
mirror_cost=m.foot_width_cost(mirror[:,1,1]-mirror[:,0,1])+m.foot_gap_cost(geometry.footprint_gap(mirror,mirror_forward))
torch.testing.assert_close(cost,mirror_cost)
torch.testing.assert_close(m.foot_width_cost(torch.tensor([.18,.25,.4])),torch.zeros(3))
assert m.foot_gap_cost(torch.tensor([0.])).item()>0
print(dict(foot_geometry_passed=True,scenario_costs=cost.tolist(),mirror_invariance=True))
print(dict(passed=True,desired_flight_fraction=.2,ideal=float(ideal),standing=float(standing),sliding=float(sliding),wrong_phase=float(wrong)))
