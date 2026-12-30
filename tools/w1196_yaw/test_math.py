"""Counterexamples: commanded turns, angle wrapping, gait rocking, reset, drift."""
import importlib.util
import math
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[2]/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_yaw/math.py'
s=importlib.util.spec_from_file_location('yaw_math',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

# Finite differences of rotated forward axis: world-z alone is not heading rate.
torch.manual_seed(42)
q=torch.randn(200,4,dtype=torch.float64);q/=q.norm(dim=-1,keepdim=True)
omega=torch.randn(200,3,dtype=torch.float64);dt=1.e-6
speed=omega.norm(dim=-1,keepdim=True)
dq=torch.cat((torch.cos(speed*dt/2),omega/speed*torch.sin(speed*dt/2)),dim=-1)
aw,av=dq[:,:1],dq[:,1:];bw,bv=q[:,:1],q[:,1:]
nextq=torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.linalg.cross(av,bv)),dim=-1)
heading,rate,valid=m.heading_and_rate(q,omega)
after,_,valid2=m.heading_and_rate(nextq,omega)
mask=valid&valid2
torch.testing.assert_close(m.wrap(after-heading)[mask]/dt,rate[mask],atol=1.e-4,rtol=1.e-4)
assert (rate[mask]-omega[mask,2]).abs().max()>.1
vertical=torch.tensor([[math.sqrt(.5),0.,math.sqrt(.5),0.]])
assert not m.heading_and_rate(vertical,torch.ones(1,3))[2].any()

h=m.HeadingHistory(4,50,.02,'cpu');cmd=torch.zeros(4,3);cmd[1,2]=1.
# 0: periodic rocking; 1: perfect commanded turning crossing pi; 2: unwanted drift;
# 3: a whole unsolicited turn, which must not wrap to zero cost.
for i in range(51):
    angle=torch.tensor([.2*math.sin(2*math.pi*i/25),3.+i*.02,i*.02*.1,2*math.pi*i/50])
    error,valid=h.push(m.wrap(angle),cmd,torch.ones(4,dtype=torch.bool))
    if i<50: assert not valid.any()
cost=m.net_yaw_cost(error,valid)
assert cost[0]<1.e-8 and cost[1]<1.e-8 and cost[2]>1 and cost[3]==4
saved=h.good[:,1:].clone();h.reset(torch.tensor([0]));torch.testing.assert_close(saved,h.good[:,1:])
error,valid=h.push(angle,cmd,torch.ones(4,dtype=torch.bool));assert not valid[0] and valid[1]
cmd[1,2]=0.
assert not h.push(angle,cmd,torch.ones(4,dtype=torch.bool))[1][1]
# Reward-time command belongs to the just-completed physics interval.
h=m.HeadingHistory(1,2,.02,'cpu');c=torch.zeros(1,3)
h.push(torch.zeros(1),c,torch.ones(1,dtype=torch.bool))
c[:,2]=1.;h.push(torch.full((1,),.02),c,torch.ones(1,dtype=torch.bool))
assert h.increments[1,0].abs()<1.e-7

base=torch.rand(1000,12,3);base[...,1]=base[...,0];base[0,0]=0
original=base.clone();ids=torch.arange(1000)
v,f=m.sample_friction(base,ids)
torch.testing.assert_close(base,original)
assert v[0,0].sum()==0 and (f>=.8).all() and (f<=1.2).all()
assert abs(float(f.mean())-1)<.005
torch.testing.assert_close(f[...,0],f[...,1])
assert not torch.equal(f[...,0],f[...,2])
assert not torch.equal(f[:,0],f[:,6])
print('PASS: finite-difference heading, commanded turn, periodic rocking, persistent drift, wrap, reset, friction centers/independence')
