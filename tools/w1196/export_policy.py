"""Package a fixed W1196 checkpoint for MuJoCo and ROS, without starting Isaac."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import torch
from torch import nn
import yaml


class ArtifactLoader(yaml.SafeLoader):
    pass


ArtifactLoader.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n)))
ArtifactLoader.add_constructor('tag:yaml.org,2002:python/object/apply:builtins.slice', lambda l, n: slice(*l.construct_sequence(n)))


def load(path):
    return yaml.load(path.read_text(), Loader=ArtifactLoader)


def vector(value, names):
    if not isinstance(value, dict):
        return [float(value or 0)] * len(names)
    result = []
    for name in names:
        matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f'Ambiguous actuator parameter for {name}')
        result.append(float(matches[0]))
    return result


def export(checkpoint, destination):
    checkpoint, destination = checkpoint.resolve(), destination.resolve()
    if (destination / 'exported/policy.pt').exists():
        raise FileExistsError(f'Use a new package directory: {destination}')
    run = checkpoint.parent
    deploy, agent, env = [load(run / 'params' / f'{name}.yaml') for name in ('deploy', 'agent', 'env')]
    robot = env['scene']['robot']
    if deploy.get('format_version') != 2:
        names = robot['joint_sdk_names']
        deploy.update(format_version=2, joint_names=names, physics_dt=float(env['sim']['dt']),
                      policy_action_clip=agent.get('clip_actions'),
                      base_init_state={'pos': list(robot['init_state']['pos']), 'rot': list(robot['init_state']['rot'])})
        deploy['actuators'] = {}
        for key in ('armature', 'friction', 'dynamic_friction', 'viscous_friction'):
            deploy[key] = [0.] * len(names)
        for name, cfg in robot['actuators'].items():
            if not cfg['class_type'].endswith(':ImplicitActuator'):
                raise ValueError('W1196 deployment retains ImplicitActuator only')
            ids = [i for i, joint in enumerate(names) if any(re.fullmatch(p, joint) for p in cfg['joint_names_expr'])]
            selected = [names[i] for i in ids]
            group = {'joint_ids': ids, 'torque_model': 'implicit_pd', 'delay': [0, 0], 'saturation_effort': None}
            for key in ('effort_limit', 'effort_limit_sim', 'velocity_limit', 'velocity_limit_sim'):
                group[key] = vector(cfg[key] if cfg.get(key) is not None else cfg[key + '_sim'], selected)
            deploy['actuators'][name] = group
            for key in ('armature', 'friction', 'dynamic_friction', 'viscous_friction'):
                for i, value in zip(ids, vector(cfg.get(key), selected)):
                    deploy[key][i] = value
    deploy['robot_model'] = 'w1196'
    deploy['encoder_zero_bias'] = False
    pace_path = run / 'pace_parameters.json' if deploy.get('pace_parameters_sha256') else None
    if pace_path is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'deploy/rl_real_py'))
        from rl_real_py.pace_config import load_pace_parameters
        # The training YAML rounds tensors to three significant digits. Use the
        # frozen full-precision dynamics used by PhysX instead of those rounded values.
        fitted, _ = load_pace_parameters(deploy, pace_path)
        deploy.update(fitted)
    policy_cfg = agent['policy']
    if policy_cfg.get('actor_obs_normalization'):
        raise ValueError('Normalized actors require their trained normalizer; not supported by this exporter')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if deploy.get('deployment_requires_command_slew_alignment'):
        state=(payload.get('infos') or {}).get('speed_curriculum')
        if not state:
            raise ValueError('Speed policy needs checkpoint-specific curriculum state')
        stage=int(state['stage']);levels=deploy['speed_curriculum']['levels']
        if not 0<=stage<len(levels) or float(state['forward_max'])!=float(levels[stage]):
            raise ValueError('Invalid checkpoint speed stage')
        deploy['commands']['base_velocity']['ranges']['lin_vel_x']=[-.3,float(levels[stage])]
        deploy['command_slew_limits']=deploy['speed_curriculum']['command_slew_limits']
        deploy['checkpoint_speed_stage']=stage
        deploy['checkpoint_forward_max']=float(levels[stage])
    weights = {k.removeprefix('actor.'): v for k, v in payload['model_state_dict'].items() if k.startswith('actor.')}
    dim = sum(len(v['scale']) * v['history_length'] for v in deploy['observations'].values())
    activation = {'elu': nn.ELU, 'relu': nn.ReLU, 'tanh': nn.Tanh}[policy_cfg['activation']]
    sizes = [dim, *policy_cfg['actor_hidden_dims'], len(deploy['joint_names'])]
    layers = []
    for i, (before, after) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(before, after))
        if i < len(sizes) - 2:
            layers.append(activation())
    actor = nn.Sequential(*layers).eval()
    actor.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError('Nonfinite checkpoint')
    params, exported = destination / 'params', destination / 'exported'
    params.mkdir(parents=True, exist_ok=True); exported.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / 'params/env.yaml', params / 'env.yaml')
    if isinstance(agent.get('exploration_std_bounds'), tuple):
        # IsaacLab serializes the V14 exploration bounds with a Python tuple tag.
        # Export plain YAML sequences for the safe loader used by MuJoCo and ROS.
        (params / 'agent.yaml').write_text(yaml.safe_dump(agent, sort_keys=False))
    else:
        shutil.copy2(run / 'params/agent.yaml', params / 'agent.yaml')
    extra_files = []
    if pace_path is not None:
        for name in ('pace_parameters.json', 'pace_replay_validation.json', 'provenance.json'):
            shutil.copy2(run / name, destination / name)
            extra_files.append(destination / name)
    (params / 'deploy.yaml').write_text(yaml.safe_dump(deploy, sort_keys=False))
    example = torch.zeros(1, dim)
    jit = torch.jit.trace(actor, example)
    jit.save(str(exported / 'policy.pt'))
    torch.onnx.export(actor, example, str(exported / 'policy.onnx'), input_names=['obs'], output_names=['actions'], opset_version=17, dynamo=False)
    from onnx.reference import ReferenceEvaluator
    reference = ReferenceEvaluator(str(exported / 'policy.onnx'))
    torch.manual_seed(42)
    for _ in range(8):
        sample = torch.randn(1, dim)
        with torch.inference_mode():
            expected = actor(sample)
            torch.testing.assert_close(jit(sample), expected)
        np.testing.assert_allclose(reference.run(None, {'obs': sample.numpy()})[0], expected.numpy(), rtol=2e-4, atol=2e-5)
    manifest = {'checkpoint': str(checkpoint), 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'iteration': int(payload['iter']), 'observation_dim': dim, 'robot_model': 'w1196',
                'validation': 'TorchScript and ONNX match checkpoint actor; no hardware acceptance',
                'files': {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [*sorted(params.iterdir()), *sorted(exported.iterdir()), *extra_files]}}
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
