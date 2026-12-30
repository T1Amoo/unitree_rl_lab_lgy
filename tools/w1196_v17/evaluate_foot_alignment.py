"""Evaluate foot angles relative to the pelvis and unassisted heading on the V17 plant."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from evaluate_pairs import MillisecondAnkleReplay, export, trial


class FootAngleReplay(MillisecondAnkleReplay):
    def reset(self):
        super().reset()
        self.angles = []

    def step(self):
        super().step()
        if abs(self.command[0]) > .05:
            axes = self.data.xmat[self.feet].reshape(2, 3, 3)[:, :, 0]
            yaw = np.arctan2(axes[:, 1], axes[:, 0]) - self.heading()
            self.angles.append(np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    trials = []
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / 'policy'
        export(args.checkpoint, package)
        sim = FootAngleReplay(package)
        for seed, prelude in ((617, 2.04), (829, 2.28)):
            sim.delay_seed = seed
            for scenario in ('stand_to_fwd05', 'backward'):
                for order in ('original', 'swapped'):
                    row = trial(sim, order, scenario, 617, prelude, 0.)
                    # Feet in the replay are always R6, L6.
                    angles = np.asarray(sim.angles[25:])
                    if len(angles):
                        row.update(mean_right_left_deg=angles.mean(axis=0).tolist(),
                                   abs_right_left_deg=np.abs(angles).mean(axis=0).tolist(),
                                   abs_right_left_p90_deg=np.percentile(np.abs(angles), 90, axis=0).tolist(),
                                   mean_abs_opening_deg=float(np.mean(np.abs(angles[:, 1]-angles[:, 0]))))
                    trials.append(row)
    result = dict(checkpoint=str(args.checkpoint), sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  deployment_heading_hold=False, trials=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(args.output)


if __name__ == '__main__':
    main()
