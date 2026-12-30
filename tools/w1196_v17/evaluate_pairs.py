"""Compare each checkpoint to 51000 under the same delays, mirrored delays, and initial state."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w1196_v14"))
from evaluate_continuation import JointCommandDelay, PhysicalTargetDelay, StressReplay, export, trial


class MirroredReplay(StressReplay):
    def set_condition(self, condition, seed, other_bias_deg):
        delays = np.random.default_rng([self.delay_seed, 31]).integers(0, 5, size=12)
        names = self.dep["joint_names"]
        if condition == "swapped":
            indices = [names.index(name.replace("_L", "_R") if "_L" in name else name.replace("_R", "_L")) for name in names]
            delays = delays[indices]
        self.encoder_bias.fill(0.)
        self.command_delay = PhysicalTargetDelay(self.nominal_steps + delays, self.encoder_bias)
        return dict(extra_delay_steps=delays.tolist(), delay_seed=self.delay_seed)


class MillisecondAnkleReplay(StressReplay):
    def __init__(self, package):
        super().__init__(package)
        self.model.opt.timestep = .001
        self.policy.decimation = round(self.policy.step_dt / self.model.opt.timestep)
        assert self.policy.decimation == 20 and self.dep["physics_dt"] == .005

    def set_condition(self, condition, seed, other_bias_deg):
        rng = np.random.default_rng([self.delay_seed, 31])
        extra = rng.integers(0, 21, size=12)
        fast_ms = 3 if self.delay_seed == 617 else 7
        names = self.dep["joint_names"]
        ankle_ms = (fast_ms, fast_ms + 10)
        if condition == "swapped":
            ankle_ms = ankle_ms[::-1]
        extra[[names.index("joint_L5"), names.index("joint_R5")]] = ankle_ms
        self.encoder_bias.fill(0.)
        self.command_delay = JointCommandDelay(5 * self.nominal_steps + extra, max_steps=30)
        return dict(delay_seed=self.delay_seed, extra_delay_ms=extra.tolist())


def measure(checkpoint, millisecond=False):
    with tempfile.TemporaryDirectory(prefix="v17-pair-") as tmp:
        package = Path(tmp) / "policy"
        export(checkpoint, package)
        sim = MillisecondAnkleReplay(package) if millisecond else MirroredReplay(package)
        rows = []
        for sim.delay_seed in (617, 829):
            for scenario in ("stand_to_fwd03", "stand_to_fwd05"):
                for order in ("original", "swapped"):
                    rows.append(trial(sim, order, scenario, 617, 2.04 if not millisecond or sim.delay_seed == 617 else 2.28, 0.))
    return dict(checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), physics_tick_s=sim.model.opt.timestep, trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--millisecond", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = measure(args.checkpoint, args.millisecond)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(args.output)
