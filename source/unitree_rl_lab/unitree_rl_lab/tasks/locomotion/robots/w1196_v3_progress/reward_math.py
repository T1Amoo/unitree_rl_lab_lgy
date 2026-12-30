"""Torch-only displacement accounting. Rewards never count reset teleportation."""
import torch


def rotate_xy(vector, yaw):
    c,s=torch.cos(yaw),torch.sin(yaw)
    return torch.stack((c*vector[:,0]-s*vector[:,1],s*vector[:,0]+c*vector[:,1]),dim=1)


def concave_tracking(actual, desired, scale):
    return 1.-((actual-desired)/scale).square().sum(-1)


class MotionWindow:
    def __init__(self, position, heading, dt, duration=1.2):
        self.dt=dt;self.steps=round(duration/dt);self.cursor=0;self.last_step=-1
        self.previous_position=position.clone();self.previous_heading=heading.clone()
        n=len(position);device=position.device
        self.actual=torch.zeros((self.steps,n,3),device=device)
        self.desired=torch.zeros_like(self.actual)
        self.sum_actual=torch.zeros((n,3),device=device);self.sum_desired=torch.zeros_like(self.sum_actual)
        self.count=torch.zeros(n,device=device,dtype=torch.long)
        self.delta=torch.zeros((n,2),device=device)

    def reset(self, ids, position, heading):
        self.previous_position[ids]=position[ids];self.previous_heading[ids]=heading[ids]
        self.actual[:,ids]=0.;self.desired[:,ids]=0.
        self.sum_actual[ids]=0.;self.sum_desired[ids]=0.;self.count[ids]=0;self.delta[ids]=0.

    def advance(self, step, position, heading, command, course_mask, course_heading):
        if step==self.last_step:return
        self.last_step=step
        delta=position[:,:2]-self.previous_position[:,:2]
        dyaw=torch.atan2(torch.sin(heading-self.previous_heading),torch.cos(heading-self.previous_heading))
        target_xy=rotate_xy(command[:,:2],self.previous_heading)
        target_xy[course_mask]=rotate_xy(command[course_mask,:2],course_heading[course_mask])
        actual=torch.cat((delta,dyaw[:,None]),dim=1)
        desired=torch.cat((target_xy,command[:,2:3]),dim=1)*self.dt
        self.sum_actual+=actual-self.actual[self.cursor]
        self.sum_desired+=desired-self.desired[self.cursor]
        self.actual[self.cursor]=actual;self.desired[self.cursor]=desired
        self.count=(self.count+1).clamp(max=self.steps)
        self.delta.copy_(delta)
        self.previous_position.copy_(position);self.previous_heading.copy_(heading)
        self.cursor=(self.cursor+1)%self.steps

    def velocities(self):
        duration=self.count.clamp(min=1).float()[:,None]*self.dt
        return self.sum_actual/duration,self.sum_desired/duration

    def observation(self, heading):
        actual,desired=self.velocities()
        return torch.cat((rotate_xy(actual[:,:2],-heading),actual[:,2:3],
                          rotate_xy(desired[:,:2],-heading),desired[:,2:3],
                          self.count.float()[:,None]/self.steps),dim=1)
