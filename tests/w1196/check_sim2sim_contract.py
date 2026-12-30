"""Check exported policy, XML mapping and history against Isaac's buffer oracle."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/w1196_v1"))
from sim2sim import ASSET, ObservationHistory, Replay, choose_checkpoint


def main():
    torch.set_num_threads(1)
    replay = Replay(choose_checkpoint(), ASSET / "w1196_scene.xml", [.2, 0., 0.])
    source = ROOT.parent / "IsaacLab-v2.3.2/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py"
    spec = importlib.util.spec_from_file_location("isaac_history", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    history = ObservationHistory(replay.deploy["observations"])
    oracle = {name: module.CircularBuffer(cfg["history_length"], 1, "cpu")
              for name, cfg in replay.deploy["observations"].items()}
    rng = np.random.default_rng(42)
    for step in range(19):
        if step in (4, 10):
            history.reset()
            for buffer in oracle.values():
                buffer.reset()
        values = {}
        expected = []
        for name, cfg in replay.deploy["observations"].items():
            values[name] = rng.normal(size=len(cfg["scale"])).astype(np.float32)
            value = values[name]
            if cfg["clip"] is not None:
                value = np.clip(value, *cfg["clip"])
            value = value * np.asarray(cfg["scale"], dtype=np.float32)
            oracle[name].append(torch.from_numpy(value).unsqueeze(0))
            expected.append(oracle[name].buffer.numpy().reshape(-1))
        np.testing.assert_array_equal(history.append(values), np.concatenate(expected))
    expected_names = [f"joint_{side}{joint}" for joint in range(1, 7) for side in "RL"]
    assert replay.policy_names == expected_names
    assert len(set(replay.actuator_ids)) == 12
    assert abs(replay.model.body_mass.sum() - 10.831118024871445) < 1e-9
    np.testing.assert_allclose(replay.data.qpos[replay.qpos_ids], replay.default)
    replay.data.qvel[replay.dof_ids] = np.linspace(-.3, .3, 12)
    # Check actual engine force, including the configured torque saturation.
    desired = replay.default + np.linspace(-.2, .2, 12)
    replay.data.ctrl[replay.actuator_ids] = desired
    import mujoco
    mujoco.mj_forward(replay.model, replay.data)
    expected_torque = np.clip(replay.kp * (desired - replay.default)
                              - replay.kd * replay.data.qvel[replay.dof_ids], -replay.limits, replay.limits)
    np.testing.assert_allclose(replay.data.actuator_force[replay.actuator_ids], expected_torque, atol=1e-10)
    exported = replay.export_actor()
    actor = torch.jit.load(str(exported)).eval()
    sample = torch.randn(8, 225)
    with torch.inference_mode():
        torch.testing.assert_close(actor(sample), replay.policy(sample))
    print("PASS: Isaac history oracle including reset/wraparound; XML joint mapping; native PD force limits; JIT policy parity")


if __name__ == "__main__":
    main()
