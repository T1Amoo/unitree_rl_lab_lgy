"""Soft flexion bands and cycle statistics, independent of simulator bindings."""
import math
import torch


def knee_bounds(phase, duty):
    swing = ((phase-duty)/(1.-duty)).clamp(0., 1.)
    lift = torch.sin(torch.pi*swing).square()
    return .25+.45*lift, .75+.45*lift


def knee_cost(knees, phase, duty):
    low, high = knee_bounds(phase, duty)
    error = torch.relu(low-knees)+torch.relu(knees-high)
    return (error/.25).square().clamp(max=4.).mean(-1)


def cycle_asymmetry_cost(mean, command, valid, command_span):
    # Entries are [R hip pitch, knee, ankle pitch, L hip pitch, knee, ankle pitch].
    # Compare whole-cycle means, never instantaneous left/right angles.
    error = torch.relu((mean[:, :3]-mean[:, 3:]).abs()-.04)
    scale = mean.new_tensor([.15,.12,.15])
    weights = mean.new_tensor([.25,.5,.25])
    cost = ((error/scale).square().clamp(max=4.)*weights).sum(-1)
    straight = torch.exp(-(command[:,1]/.12).square()-(command[:,2]/.4).square())
    settled = (command_span.abs() <= command.new_tensor([.05,.05,.1])).all(-1)
    return cost*straight*valid.float()*settled.float()


def orientation_cost(gravity, command):
    pitch = torch.asin(gravity[:,0].clamp(-1.,1.))
    roll = torch.atan2(-gravity[:,1],-gravity[:,2])
    band = math.radians(5.)+math.radians(7.)*(command[:,0].abs()/.6).clamp(max=1.)
    pc=(torch.relu(pitch.abs()-band)/math.radians(15.)).square()
    rc=(torch.relu(roll.abs()-math.radians(5.))/math.radians(10.)).square()
    return (pc+rc).clamp(max=4.)


class CycleHistory:
    def __init__(self, count, steps, device):
        self.steps=steps;self.index=0
        self.q=torch.zeros(steps,count,6,device=device)
        self.commands=torch.zeros(steps,count,3,device=device)
        self.count=torch.zeros(count,dtype=torch.long,device=device)

    def reset(self, ids):
        self.q[:,ids]=0.;self.commands[:,ids]=0.;self.count[ids]=0

    def push(self, q, command, lengths=None):
        self.q[self.index]=q;self.commands[self.index]=command
        self.index=(self.index+1)%self.steps
        self.count=(self.count+1).clamp(max=self.steps)
        if lengths is not None:
            age = (self.index - 1 - torch.arange(self.steps, device=q.device)) % self.steps
            used = age[:,None] < lengths
            mean = (self.q * used[:,:,None]).sum(0) / lengths[:,None]
            high = self.commands.masked_fill(~used[:,:,None], -torch.inf).amax(0)
            low = self.commands.masked_fill(~used[:,:,None], torch.inf).amin(0)
            return mean, self.count >= lengths, high - low
        mean=self.q.sum(0)/self.count.clamp_min(1)[:,None]
        span=self.commands.amax(0)-self.commands.amin(0)
        return mean,self.count>=self.steps,span
