"""Actor-only transfer for installed RSL-RL 3.1.2; never resume the old critic."""
import hashlib
from pathlib import Path
import torch


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transfer_actor(runner, checkpoint):
    if runner.alg.optimizer.state or runner.current_learning_iteration != 0:
        raise ValueError('Actor transfer requires a fresh runner and optimizer')
    checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    source = checkpoint_data['model_state_dict']
    policy = runner.alg.policy
    target = policy.state_dict()
    keys = {k for k in target if k.startswith(('actor.', 'actor_obs_normalizer.'))
            or k in ('std', 'log_std')}
    source_keys = {k for k in source if k.startswith(('actor.', 'actor_obs_normalizer.'))
                   or k in ('std', 'log_std')}
    if not keys or keys != source_keys:
        raise ValueError(f'Actor interface mismatch: {keys ^ source_keys}')
    for key in keys:
        if target[key].shape != source[key].shape or not torch.isfinite(source[key]).all():
            raise ValueError(f'Invalid actor tensor {key}')
    critic_before = {k: v.clone() for k, v in target.items() if k not in keys}
    target.update({k: source[k] for k in keys})
    policy.load_state_dict(target, strict=True)
    for key, value in critic_before.items():
        torch.testing.assert_close(policy.state_dict()[key], value, rtol=0, atol=0)
    # A mature low-variance actor must not receive a cold-start 1e-3 Adam step.
    # The V8 actor used 1e-5; starting 100x higher destroyed its gait in one PPO
    # update on the cloud. Copy only the scalar rate, never optimizer moments.
    groups = checkpoint_data.get('optimizer_state_dict', {}).get('param_groups', [])
    source_rate = float(groups[0]['lr']) if groups else 1e-5
    import math
    if not math.isfinite(source_rate) or source_rate <= 0:
        raise ValueError('Invalid source learning rate')
    transfer_rate = min(1e-4, max(1e-5, source_rate))
    runner.alg.learning_rate = transfer_rate
    for group in runner.alg.optimizer.param_groups:
        group['lr'] = transfer_rate
    return {'checkpoint': str(Path(checkpoint).resolve()), 'sha256': sha256(checkpoint),
            'source_iteration': checkpoint_data.get('iter'),
            'copied_keys': sorted(keys), 'critic_unchanged': True,
            'optimizer_reset': True, 'stage_iteration': 0,
            'source_learning_rate': source_rate, 'initial_learning_rate': transfer_rate}


def resume_training(runner, checkpoint):
    """Restore actor, critic, normalizers and Adam state; restart simulation episodes."""
    data=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not all(torch.isfinite(v).all() for v in data['model_state_dict'].values()):
        raise ValueError('Nonfinite resume policy')
    runner.load(str(checkpoint),load_optimizer=True,map_location=str(runner.device))
    for key,value in data['model_state_dict'].items():
        torch.testing.assert_close(runner.alg.policy.state_dict()[key].cpu(),value,rtol=0,atol=0)
    actual=runner.alg.optimizer.state_dict();expected=data['optimizer_state_dict']
    assert actual['param_groups']==expected['param_groups']
    assert actual['state'].keys()==expected['state'].keys() and actual['state']
    for key,values in expected['state'].items():
        for name,value in values.items():
            other=actual['state'][key][name]
            if torch.is_tensor(value):
                assert torch.isfinite(value).all()
                torch.testing.assert_close(other.cpu(),value,rtol=0,atol=0)
            else: assert other==value
    assert runner.current_learning_iteration==data['iter']
    # RSL saves after updating `iter`; next update must be iter+1.
    runner.current_learning_iteration=int(data['iter'])+1
    runner.alg.learning_rate=float(actual['param_groups'][0]['lr'])
    return dict(checkpoint=str(Path(checkpoint).resolve()),sha256=sha256(checkpoint),
                source_iteration=int(data['iter']),next_iteration=runner.current_learning_iteration,
                model_exact=True,optimizer_exact=True,learning_rate=runner.alg.learning_rate,
                simulation_episodes_reinitialized=True,terrain_curriculum_reinitialized=True)
