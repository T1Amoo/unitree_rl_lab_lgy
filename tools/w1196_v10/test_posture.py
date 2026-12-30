"""Counterexample and reset tests for knee/cycle constraints."""
import importlib.util
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[2]/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v10/posture_math.py'
s=importlib.util.spec_from_file_location('posture_math',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
phase=torch.tensor([[.2,.7],[.7,.2]]);duty=torch.tensor([[.4],[.4]])
low,high=m.knee_bounds(phase,duty)
assert low[0,0]==.25 and torch.isclose(low[0,1],torch.tensor(.7))
healthy=(low+high)/2
torch.testing.assert_close(m.knee_cost(healthy,phase,duty),torch.zeros(2))
assert (m.knee_cost(torch.zeros_like(healthy),phase,duty)>0).all()
assert (m.knee_cost(torch.full_like(healthy,1.4),phase,duty)>0).all()
torch.testing.assert_close(m.knee_cost(healthy-.3,phase,duty),m.knee_cost((healthy-.3).flip(1),phase.flip(1),duty))
h=m.CycleHistory(2,25,'cpu');cmd=torch.zeros(2,3)
for i in range(25):
    phi=2*torch.pi*i/25
    r=torch.tensor([.1,.5,-.25])+torch.sin(torch.tensor(phi))*torch.tensor([.2,.3,.1])
    l=torch.tensor([.1,.5,-.25])-torch.sin(torch.tensor(phi))*torch.tensor([.2,.3,.1])
    q=torch.cat([r,l]).repeat(2,1);q[1,4]+=.25
    mean,valid,span=h.push(q,cmd)
cost=m.cycle_asymmetry_cost(mean,cmd,valid,span)
assert cost[0]<1e-8 and cost[1]>.5, 'Alternation is free; permanent knee bias is penalized'
swapped=torch.cat([mean[:,3:],mean[:,:3]],1)
torch.testing.assert_close(cost,m.cycle_asymmetry_cost(swapped,cmd,valid,span))
turn=cmd.clone();turn[:,2]=1.
assert m.cycle_asymmetry_cost(mean,turn,valid,span)[1]<cost[1]*.01
assert m.cycle_asymmetry_cost(mean,cmd,valid,torch.ones_like(span)).sum()==0
before=h.q[:,1].clone();h.reset(torch.tensor([0]));torch.testing.assert_close(h.q[:,1],before)
mean,valid,span=h.push(torch.zeros(2,6),cmd)
assert not valid[0] and valid[1] and h.count[0]==1
assert m.cycle_asymmetry_cost(mean,cmd,valid,span)[0]==0
g=torch.tensor([[0.,0.,-1.],[.5,0.,-.8660254]])
assert m.orientation_cost(g,cmd)[0]==0 and m.orientation_cost(g,cmd)[1]>0
print({'passed':True,'alternating_cycle_cost':float(cost[0]),'biased_knee_cost':float(cost[1]),'partial_reset_isolation':True})
