"""Original implicit PD with the fitted command delay, not an explicit PD replacement."""
from isaaclab.actuators import ImplicitActuator, ImplicitActuatorCfg
from isaaclab.utils import configclass
import torch
from .delay import FixedJointDelay


class PaceImplicitActuator(ImplicitActuator):
    def __init__(self,cfg,*args,**kwargs):
        super().__init__(cfg,*args,**kwargs)
        self.command_delay=FixedJointDelay([cfg.command_delay_steps[n] for n in self.joint_names],
                                           self._num_envs,self._device)
        self._reset_forward=torch.ones(self._num_envs,dtype=torch.bool,device=self._device)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        self.command_delay.reset(env_ids)
        self._reset_forward[slice(None) if env_ids is None else env_ids]=True

    def compute(self,control_action,joint_pos,joint_vel):
        # Isaac writes cached targets once in reset/forward before the first new
        # policy action. Hold the freshly reset physical position for that write;
        # never seed a new episode's delay queue with the previous episode's target.
        target=torch.where(self._reset_forward[:,None],joint_pos,control_action.joint_positions)
        self._reset_forward.fill_(False)
        control_action.joint_positions=self.command_delay.compute(target)
        return super().compute(control_action,joint_pos,joint_vel)


@configclass
class PaceImplicitActuatorCfg(ImplicitActuatorCfg):
    class_type: type=PaceImplicitActuator
    command_delay_steps: dict[str,int]={}
