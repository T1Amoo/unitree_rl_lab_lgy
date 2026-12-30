"""Validate the migrated biped stack, source paths and an actual sm_120 CUDA kernel."""
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import platform
import sys

import torch

import os as _root_env
root = Path(_root_env.environ["V17_ROOT"]).resolve(strict=True)
expected = {"isaacsim": "5.1.0.0", "isaaclab": "0.54.2", "rsl-rl-lib": "3.1.2",
            "torch": "2.7.0+cu128", "pace-sim2real": "0.2.0", "unitree-rl-lab": "0.2.1"}
versions = {name: md.version(name) for name in expected}
assert versions == expected, versions
assert sys.version_info[:2] == (3, 11)
assert Path(sys.prefix).resolve() == root / "miniconda3/envs/biped"
sources = {name: str(Path(importlib.util.find_spec(name).origin).resolve())
           for name in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl",
                        "isaaclab_mimic", "isaaclab_contrib", "unitree_rl_lab", "pace_sim2real")}
assert all(Path(path).is_relative_to(root) for path in sources.values()), sources
assert Path(sources["isaaclab"]).is_relative_to(root / "IsaacLab-v2.3.2")
assert torch.cuda.get_device_capability() == (12, 0)
x = torch.arange(8, device="cuda", dtype=torch.float32)
torch.testing.assert_close(x @ x, torch.tensor(140., device="cuda"))
torch.cuda.synchronize()
print(json.dumps(dict(python=platform.python_version(), environment=sys.prefix, versions=versions,
                      sources=sources, torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                      cuda_compute_test=True), indent=2))
