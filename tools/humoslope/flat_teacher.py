"""Frozen warm-start actor, soft flat-only consolidation after each PPO update."""
import copy
import torch


class FlatTeacher:
    def __init__(self,algorithm,flat_mask,weight=.25,samples_per_step=128):
        self.alg=algorithm;self.mask=flat_mask;self.weight=weight;self.samples=samples_per_step
        policy=algorithm.policy
        if policy.state_dependent_std:raise ValueError('Expected deterministic actor head')
        self.teacher=copy.deepcopy(policy.actor).eval().requires_grad_(False)
        self.normalizer=copy.deepcopy(policy.actor_obs_normalizer).eval().requires_grad_(False)
        self.batch=[];self.original_act=algorithm.act;self.original_update=algorithm.update
        algorithm.act=self.act;algorithm.update=self.update

    def act(self,observations):
        ids=torch.nonzero(self.mask()).flatten()
        if len(ids):
            ids=ids[torch.randperm(len(ids),device=ids.device)[:self.samples]]
            # Rollout collection is under inference_mode. Clone again outside it before backward.
            self.batch.append(self.alg.policy.get_actor_obs(observations)[ids].detach().clone())
        return self.original_act(observations)

    def update(self):
        metrics=self.original_update()
        if self.batch:
            obs=torch.cat(self.batch).clone()
            with torch.no_grad(): target=self.teacher(self.normalizer(obs))
            actor=self.alg.policy
            # Explicit auxiliary actor step with the same low learning rate and Adam state.
            predicted=actor.actor(actor.actor_obs_normalizer(obs))
            mse=(predicted-target).square().mean()
            self.alg.optimizer.zero_grad()
            (self.weight*mse).backward()
            torch.nn.utils.clip_grad_norm_(actor.actor.parameters(),self.alg.max_grad_norm)
            self.alg.optimizer.step()
            metrics['flat_teacher_mse']=float(mse.detach())
            metrics['flat_teacher_samples']=float(len(obs))
        else:
            metrics['flat_teacher_mse']=0.;metrics['flat_teacher_samples']=0.
        self.batch.clear()
        return metrics


def install(runner,env):
    from revision_v2 import terrain_state
    def flat_mask():
        s=terrain_state(env)
        # Root AND entire lookahead must be flat: do not anchor approaching ramps.
        flat=(s.v2_flat>.99)&(s.plane.normal[:,:2].norm(dim=-1)<.02)&s.plane.valid
        upright=(-s.robot.data.projected_gravity_b[:,2])>.98
        return flat&upright&(env.episode_length_buf>30)
    return FlatTeacher(runner.alg,flat_mask)
