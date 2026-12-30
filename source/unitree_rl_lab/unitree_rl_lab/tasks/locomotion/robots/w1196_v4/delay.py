"""Per-joint command delay measured in physics steps, with independent episode reset."""
import torch


class FixedJointDelay:
    def __init__(self, delays, num_envs, device):
        delays=torch.as_tensor(delays,dtype=torch.long,device=device)
        if delays.ndim!=1 or bool(((delays<0)|(delays>6)).any()):
            raise ValueError('Expected one 0..6 physics-step delay per joint')
        self.delays=delays.repeat(num_envs,1)
        self.buffer=torch.zeros(7,num_envs,len(delays),device=device)
        self.pending=torch.ones(num_envs,dtype=torch.bool,device=device)
        self.rows=torch.arange(num_envs,device=device)[:,None]
        self.columns=torch.arange(len(delays),device=device)[None,:]
        self.pointer=0

    def reset(self,env_ids=None):
        self.pending[slice(None) if env_ids is None else env_ids]=True

    def compute(self,target):
        # The first target fills prehistory, matching PACE target[max(k-delay,0)].
        # Reset only selected environments; unreset histories retain their phase.
        self.buffer.copy_(torch.where(self.pending[None,:,None],target[None],self.buffer))
        self.pending.fill_(False)
        self.buffer[self.pointer]=target
        output=self.buffer[(self.pointer-self.delays)%7,self.rows,self.columns].clone()
        self.pointer=(self.pointer+1)%7
        return output
