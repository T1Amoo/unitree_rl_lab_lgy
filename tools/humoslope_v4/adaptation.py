"""Recover the verified colleague 91600 actor; adapt only the dynamics baseline.

No original critic, optimizer, or exploration standard deviation was exported.
This is an actor warm start, never a claimed full checkpoint resume.
"""
import hashlib
import json
from pathlib import Path
import torch
import yaml

EXPECTED_CHECKPOINT = 'c60b5b05b6348fbb840c5d58fcb0a11734c17f3648f1363caf0b4567f2ddf3ad'
EXPECTED_JIT = 'c022054427f2f37122305e2f1ad12571b977a77ebe0423d7f87cc7115510a515'
EXPECTED_BODY = '05da248632720b50bda702f7577f13635a8b5ee3b5589bf7afe96506bfe0be92'


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor('tag:yaml.org,2002:python/tuple', lambda l,n: tuple(l.construct_sequence(n)))
Loader.add_constructor('tag:yaml.org,2002:python/object/apply:builtins.slice', lambda l,n: slice(*l.construct_sequence(n)))


def load(path):
    return yaml.load(Path(path).read_text(), Loader=Loader)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_package(package):
    p=Path(package);manifest=json.loads((p/'manifest.json').read_text())
    assert manifest['iteration']==91600 and manifest['checkpoint_sha256']==EXPECTED_CHECKPOINT
    for name,sha in manifest['files'].items():
        assert digest(p/name)==sha, name
    assert digest(p/'exported/policy.pt')==EXPECTED_JIT
    assert digest(p/'params/body_env_cfg.py')==EXPECTED_BODY
    receipt=json.loads((p/'params/policy_snapshot.json').read_text())
    assert receipt['validation']['checkpoint_jit_onnx_mlp_parameters_bitwise_equal']
    assert receipt['policy']['obs_normalization'] is False
    return dict(source_iteration=91600,original_checkpoint_sha256=EXPECTED_CHECKPOINT,
        original_checkpoint_available=False,exported_actor_sha256=EXPECTED_JIT,
        identity_basis='frozen checkpoint-to-JIT bitwise parameter parity receipt plus current package hash verification',
        package=str(p.resolve()),critic_and_optimizer_restored=False)


def canonical(value):
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [canonical(v) for v in value]
    if isinstance(value,slice):return [value.start,value.stop,value.step]
    if isinstance(value,str) and ':' in value:
        return value.split(':')[-1].replace('ActionAccelerationPenalty','action_acc_l2')
    return value


def audit_configuration(run, package):
    """Compare exported effective config, after all environment customization."""
    ref=load(Path(package)/'params/env.yaml');actual=load(Path(run)/'params/env.yaml')
    verified={}
    for name in ('rewards','observations','actions','commands','events','curriculum','terminations','gait'):
        a,b=canonical(ref[name]),canonical(actual[name])
        if name=='commands':
            # Headless marker visibility has no control/dynamics effect.
            a['base_velocity']['debug_vis']=b['base_velocity']['debug_vis']=False
        assert a==b, f'Colleague configuration drift: {name}'
        verified[name]=True
    a,b=canonical(ref['scene']['terrain']),canonical(actual['scene']['terrain'])
    for value in (a,b):
        value.pop('num_envs',None);value.pop('visual_material',None)
    assert a==b, 'Colleague terrain distribution changed'
    for name in ('decimation','episode_length_s'):
        assert ref[name]==actual[name]
    assert ref['sim']['dt']==actual['sim']['dt']==.005
    dep=load(Path(run)/'params/deploy.yaml');old=load(Path(package)/'params/deploy.yaml')
    for name in ('joint_names','joint_ids_map','default_joint_pos','observations','actions','step_dt','gait_period','stiffness','damping'):
        assert canonical(dep[name])==canonical(old[name]),f'Actor or PD interface drift: {name}'
    return dict(sections_equal=verified,terrain_equal=True,actor_interface_equal=True,
        pd_equal=True,known_port_difference='ActionAccelerationPenalty isolates per-environment reset history; same second-difference formula and weight',
        rendering_only_differences=['command debug marker disabled','terrain visual material omitted'],
        actuator_change='All 12 joints use the frozen official PACE DC dynamics and measured nominal delays plus existing group randomization',
        no_v3_directed_reset_or_teacher=True,no_v10_posture_reward=True)


def configure_agent(agent):
    agent.experiment_name='w1196_humoslope_v4_colleague_pace'
    agent.run_name='from_colleague91600_pace_seed42'
    agent.algorithm.schedule='fixed'
    agent.algorithm.learning_rate=1e-5
    agent.policy.init_noise_std=.15


def install(runner, package, output, observation, warmup_updates=200):
    proof=verify_package(package);out=Path(output)
    assert runner.current_learning_iteration==0 and not runner.alg.optimizer.state
    jit=torch.jit.load(str(Path(package)/'exported/policy.pt'),map_location='cpu').eval()
    weights=jit.state_dict();mapped={k.replace('mlp.','actor.',1):v for k,v in weights.items()}
    policy=runner.alg.policy;state=policy.state_dict()
    actor_keys={k for k in state if k.startswith('actor.')}
    assert set(mapped)==actor_keys
    critic_before={k:v.clone() for k,v in state.items() if k.startswith('critic.')}
    for k,v in mapped.items():
        assert v.shape==state[k].shape and torch.isfinite(v).all()
        state[k]=v
    policy.load_state_dict(state,strict=True)
    for k,v in critic_before.items():torch.testing.assert_close(policy.state_dict()[k],v,rtol=0,atol=0)
    for k,v in mapped.items():torch.testing.assert_close(policy.state_dict()[k].cpu(),v,rtol=0,atol=0)
    assert torch.allclose(policy.std,torch.full_like(policy.std,.15))
    # Compare on real initial observations plus broad synthetic inputs.
    sample=torch.cat((observation['policy'][:32].cpu(),torch.randn(32,705)),0)
    device=next(policy.parameters()).device
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.inference_mode():
            expected=jit(sample);actual=policy.actor(sample.to(device)).cpu()
    finally:torch.backends.cuda.matmul.allow_tf32=tf32
    torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
    actor_params=[p for n,p in policy.named_parameters() if n.startswith('actor.') or n in ('std','log_std')]
    for p in actor_params:p.requires_grad_(False)
    update=runner.alg.update
    updates=0
    def wrapped_update():
        nonlocal updates
        warm=updates<warmup_updates
        for p in actor_params:p.requires_grad_(not warm)
        lr=1e-4 if warm else 1e-5
        runner.alg.learning_rate=lr
        for group in runner.alg.optimizer.param_groups:group['lr']=lr
        losses=update();updates+=1
        if warm:
            for k,v in mapped.items():torch.testing.assert_close(policy.state_dict()[k].cpu(),v,rtol=0,atol=0)
        if updates in (1,warmup_updates,warmup_updates+1) or updates%100==0:
            delta=max(float((policy.state_dict()[k].detach().cpu()-v).abs().max()) for k,v in mapped.items())
            status=dict(ppo_updates=updates,critic_only_update=warm,actor_updates=max(0,updates-warmup_updates),
                learning_rate=lr,actor_max_parameter_change=delta,noise_std=policy.std.detach().cpu().tolist())
            (out/'adaptation_status.json').write_text(json.dumps(status,indent=2)+'\n')
            print('[HUMO V4 ADAPTATION] '+json.dumps(status),flush=True)
        return losses
    runner.alg.update=wrapped_update
    proof.update(actor_tensors_bitwise_restored=True,numeric_parity_uses_float32_not_tf32=True,initial_actor_output_max_error=float((actual-expected).abs().max()),
        critic_fresh=True,optimizer_fresh=True,noise_std_reinitialized=.15,
        action_angle_noise_std_rad=.0375,critic_warmup_updates=warmup_updates,
        critic_warmup_learning_rate=1e-4,actor_finetune_fixed_learning_rate=1e-5,
        additional_teacher_loss=False,original_training_noise_std_unknown=True)
    (out/'actor_transfer_verified.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof
