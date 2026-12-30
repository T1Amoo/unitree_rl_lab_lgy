"""Export a deployment-only, mirror-equivariant W1196 actor from a verified 705D walking package."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
MIRROR_SOURCE = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2/mdp/symmetry.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MirrorActor(torch.nn.Module):
    def __init__(self, actor, symmetry):
        super().__init__()
        self.actor = actor
        perm, sign = symmetry._mirror_maps("policy", 705, torch.device("cpu"))
        self.register_buffer("obs_perm", perm)
        self.register_buffer("obs_sign", sign)
        self.register_buffer("act_perm", torch.tensor(symmetry._J_PERM))
        self.register_buffer("act_sign", torch.tensor(symmetry._J_SIGN))

    def forward(self, obs):
        mirrored_obs = obs.index_select(-1, self.obs_perm) * self.obs_sign
        mirrored_action = self.actor(mirrored_obs).index_select(-1, self.act_perm) * self.act_sign
        return (self.actor(obs) + mirrored_action) * 0.5


def export(source, destination):
    source = source.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    meta = json.loads((source / "manifest.json").read_text())
    assert meta["robot_model"] == "w1196" and meta["observation_dim"] == 705 and "deployment_transform" not in meta
    cfg = yaml.safe_load((source / "params/deploy.yaml").read_text())
    terms = [(name, len(v["scale"]), v["history_length"]) for name, v in cfg["observations"].items()]
    assert terms == [(name, dim, 15) for name, dim in zip(
        ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel", "joint_vel_rel", "last_action", "gait_phase"),
        (3, 3, 3, 12, 12, 12, 2))]
    names = [cfg["joint_names"][i] for i in cfg["joint_ids_map"]]
    alternating = [[f"joint_{side}{i}" for i in range(1, 7) for side in order] for order in ('RL', 'LR')]
    assert names in alternating
    for name, checksum in meta["files"].items():
        assert digest(source / name) == checksum, name

    spec = importlib.util.spec_from_file_location("w1196_training_mirror", MIRROR_SOURCE)
    symmetry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(symmetry)
    actor = torch.jit.load(str(source / "exported/policy.pt"), map_location="cpu").eval()
    model = MirrorActor(actor, symmetry).eval()
    example = torch.zeros(1, 705)
    torch.set_num_threads(1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        package = Path(tmp) / "package"
        for name in meta["files"]:
            dest = package / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name not in ("exported/policy.pt", "exported/policy.onnx"):
                shutil.copy2(source / name, dest)
        traced = torch.jit.trace(model, example)
        traced.save(str(package / "exported/policy.pt"))
        path = package / "exported/policy.onnx"
        torch.onnx.export(traced, example, str(path), input_names=["obs"], output_names=["actions"],
                          opset_version=17, dynamo=False)
        onnx.checker.check_model(str(path))
        orig = ReferenceEvaluator(str(source / "exported/policy.onnx"))
        new = ReferenceEvaluator(str(path))
        rng = np.random.default_rng(42)
        for _ in range(12):
            x = rng.standard_normal((1, 705)).astype(np.float32)
            mx = x[:, model.obs_perm.numpy()] * model.obs_sign.numpy()
            y = orig.run(None, {"obs": x})[0]
            my = orig.run(None, {"obs": mx})[0]
            expected = (y + my[:, model.act_perm.numpy()] * model.act_sign.numpy()) * .5
            output = new.run(None, {"obs": x})[0]
            np.testing.assert_allclose(output, expected, rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(new.run(None, {"obs": mx})[0][:, model.act_perm.numpy()] * model.act_sign.numpy(),
                                       output, rtol=2e-4, atol=2e-5)
        meta["deployment_transform"] = dict(formula="0.5*(pi(x)+M_a*pi(M_o*x))",
                                           source_onnx_sha256=meta["files"]["exported/policy.onnx"],
                                           training_symmetry_sha256=digest(MIRROR_SOURCE))
        meta["validation"] = "Derived deployment actor, ONNX checked against the two-pass source ONNX."
        meta["files"] = {name: digest(package / name) for name in meta["files"]}
        (package / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        package.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
