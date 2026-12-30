"""Check frozen dynamics and actual 200 Hz drive targets, including reset history."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196'))
from sim2sim import Replay
from command_delay import JointCommandDelay
from rl_real_py.deployment_config import validate_actuators

torch.set_num_threads(1)
source = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v4/delay.py'
spec = importlib.util.spec_from_file_location('training_delay', source)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
rng = np.random.default_rng(42)
delays = np.arange(12) % 7
queue = JointCommandDelay(delays)
oracle = module.FixedJointDelay(delays, 1, 'cpu')
for episode in range(2):
    initial = rng.normal(size=12).astype(np.float32)
    queue.reset(initial); oracle.reset(); oracle.compute(torch.from_numpy(initial)[None])
    for _ in range(32):
        target = rng.normal(size=12).astype(np.float32)
        np.testing.assert_array_equal(queue.compute(target), oracle.compute(torch.from_numpy(target)[None])[0].numpy())

replay = Replay(ROOT / 'deploy/policies/w1196_walk_v4_17000')
parameters = json.loads((replay.run_dir / 'pace_parameters.json').read_text())['joints']
names = replay.dep['joint_names']
for field, actual in [('armature', replay.model.dof_armature[replay.dofs]),
                      ('viscous_friction', replay.model.dof_damping[replay.dofs]),
                      ('static_dynamic_friction', replay.model.dof_frictionloss[replay.dofs])]:
    np.testing.assert_array_equal(actual, [parameters[n.removeprefix('joint_')][field] for n in names])
try:
    validate_actuators(replay.dep)
except ValueError:
    pass
else:
    raise AssertionError('PACE dynamics accepted without their frozen parameter artifact')

original_step = mujoco.mj_step
targets = []
def record_step(model, data):
    targets.append(data.ctrl[replay.motors].copy())
    original_step(model, data)

for episode in range(2):
    replay.reset(); targets.clear()
    oracle.reset(); oracle = module.FixedJointDelay(replay.command_delay.delays, 1, 'cpu')
    oracle.compute(torch.from_numpy(replay.target.copy())[None])
    with patch.object(mujoco, 'mj_step', side_effect=record_step):
        for _ in range(4):
            replay.step()
            for actual in targets[-replay.policy.decimation:]:
                expected = oracle.compute(torch.from_numpy(replay.target)[None])[0].numpy()
                np.testing.assert_array_equal(actual, expected)
    assert len(targets) == 16 and np.isfinite(replay.data.qpos).all()

report = dict(passed=True, checks=['0..6 step delay matches training including reset',
    'actual MuJoCo drive targets updated each physics step', 'full-precision fitted dynamics by joint name',
    'PACE dynamics require their frozen parameter artifact'], mujoco_version=mujoco.__version__,
    parameters_sha256=replay.dep['pace_parameters_sha256'])
output = ROOT / 'reports/w1196_v4_17000'; output.mkdir(exist_ok=True, parents=True)
(output / 'actuator_checks.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
