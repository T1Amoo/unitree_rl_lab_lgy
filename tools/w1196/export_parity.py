"""Attach checkpoint-specific CPU TorchScript parity fixtures for robot ONNX checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'deploy/rl_real_py'))
from rl_real_py.deployment_config import load_settings
from rl_real_py.policy_runtime import Policy

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', type=Path, required=True)
args = parser.parse_args()
run = args.run.resolve()
manifest_path = run / 'manifest.json'
manifest = json.loads(manifest_path.read_text())
for name, expected in manifest['files'].items():
    if hashlib.sha256((run/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Package changed: ' + name)
cfg, _, _ = load_settings(ROOT / 'deploy/rl_real_py/configs/common.yaml')
cfg['inference_backend'] = 'torch'
policy = Policy(cfg, run, ROOT)
observations = np.random.default_rng(17000).normal(0., .5, (300, policy.input_dim)).astype(np.float32)
observations[0] = 0.
actions = np.stack([policy._infer(x) for x in observations])
targets = np.stack([policy._target_from_action(action) for action in actions])
folder = run / 'validation'
folder.mkdir(exist_ok=False)
np.savez_compressed(folder / 'policy_parity.npz', observations=observations, actions=actions, targets=targets)
metadata = dict(iteration=manifest['iteration'], checkpoint_sha256=manifest['checkpoint_sha256'],
    samples=len(observations), real_joint_names=policy.real_joint_names,
    reference='CPU TorchScript exported and verified against checkpoint actor; synthetic input parity only')
(folder/'policy_parity.json').write_text(json.dumps(metadata, indent=2)+'\n')
for path in folder.iterdir():
    manifest['files'][str(path.relative_to(run))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(metadata, indent=2))
