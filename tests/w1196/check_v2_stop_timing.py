"""Check train/deployment stop timing, zero start, yaw commands and independent resets."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "gait", ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2/mdp/gait.py"
)
gait = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gait)
sys.path.insert(0, str(ROOT / "deploy/rl_real_py"))
from rl_real_py.policy_runtime import Policy


def main():
    command = torch.zeros(3, 3)
    env = SimpleNamespace(
        episode_length_buf=torch.zeros(3, dtype=torch.long), step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    weight = lambda update=True: gait.gait_motion_weight(env, 1e-6, 1.2, update_state=update)
    torch.testing.assert_close(weight(), torch.zeros(3))
    command[0, 0], command[1, 2] = 0.2, 0.01
    env.episode_length_buf[:] = 1
    torch.testing.assert_close(weight(), torch.tensor([1., 1., 0.]))
    # Rewards see the outgoing moving command but must not extend its timestamp.
    env.episode_length_buf[:] = 2
    weight(False)
    command.zero_()
    torch.testing.assert_close(weight(), torch.tensor([1-.02/1.2, 1-.02/1.2, 0.]))
    for step in (15, 31, 60, 61, 80):
        env.episode_length_buf[:] = step
        expected = max(0., 1-(step-1)*.02/1.2)
        torch.testing.assert_close(weight(), torch.tensor([expected, expected, 0.]))
        torch.testing.assert_close(weight(False), weight())
    command[0, 1] = -1e-4
    torch.testing.assert_close(weight(), torch.tensor([1., 0., 0.]))
    command.zero_()
    env.episode_length_buf[0] = 0
    torch.testing.assert_close(weight(), torch.zeros(3))
    command[1, 0] = .1
    weight()
    command.zero_()
    env.episode_length_buf[1] += 1
    env.episode_length_buf[2] = 0
    torch.testing.assert_close(weight(), torch.tensor([0., 1-.02/1.2, 0.]))

    package = ROOT / "deploy/policies/w1196_walk_v2_8500"
    with tempfile.TemporaryDirectory() as directory:
        test_package = Path(directory)
        (test_package / "params").mkdir()
        (test_package / "params/agent.yaml").symlink_to(package / "params/agent.yaml")
        (test_package / "exported").symlink_to(package / "exported", target_is_directory=True)
        dep = yaml.safe_load((package / "params/deploy.yaml").read_text())
        dep["observations"]["gait_phase"]["params"] = {
            "gate_by_cmd": True, "command_threshold": 1e-6, "stop_transition_time": 1.2,
        }
        (test_package / "params/deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False))
        policy = Policy({"publish_rate": 200, "inference_backend": "torch",
                         "joint_index_in_real": [n.removeprefix("joint_") for n in dep["joint_names"]]},
                        test_package, ROOT)
        policy.obs_raw[3] = 1.
        command.zero_()
        env.episode_length_buf.zero_()
        if hasattr(env, "_gait_motion_state"):
            del env._gait_motion_state
        for step in range(211):
            cmd = [0., 0., 0.]
            if 5 <= step < 30:
                cmd[0] = .2
            if 110 <= step < 130:
                cmd[2] = .01
            if step == 210:
                cmd[1] = -1e-4
            command[0] = torch.tensor(cmd)
            env.episode_length_buf[:] = step
            w = float(weight()[0])
            policy.cmd[:] = cmd
            policy.policy_step = step
            actual = policy._build_terms()[policy.obs_names.index("gait_phase")]
            phase = 2*np.pi*((step*.02/.6) % 1.)
            np.testing.assert_allclose(actual, np.array([np.sin(phase), np.cos(phase)])*w, atol=2e-6)
        policy.cmd[:] = 0.
        policy.reset()
        np.testing.assert_array_equal(policy._build_terms()[policy.obs_names.index("gait_phase")], [0., 0.])
    result = {"passed": True, "checks": ["initial zero command", "1.2 second fade",
              "reward before command resampling", "independent resets", "pure yaw and tiny commands",
              "211-step train/deployment phase parity", "deployment reset"],
              "note": "Timing validation only; no claim that an untrained policy stands still"}
    report = ROOT / "reports/w1196_v2_stop/timing_check.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
