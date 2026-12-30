"""Quiet, sustained force, spring pull and impulse benchmarks on the shared paired plant."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from build_handoff_bank import ROOT, Replay, set_plant, sha256
sys.path.insert(0, str(ROOT / 'tools/w1196_v8'))
from pull_trials import trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--fixed-pd', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sim = Replay(args.package)
    plant = ROOT / 'reports/w1196_v14_paired_fit_20261126/pace_parameters.json'
    set_plant(sim, plant)
    if args.fixed_pd:
        np.testing.assert_allclose(sim.policy.action_offset[sim.policy.sim2real], sim.policy.default_real)
        sim.policy._infer = lambda _: np.zeros(12, dtype=np.float32)
    results = defaultdict(list)
    for seed in (103, 287):
        for bearing in (0, 90, 180, 270):
            for name, fraction, duration, optional_kwargs in (
                    ('quiet', 0., 1., {}), ('light', .07, .25, {}),
                    ('force18', .18, 1., {}), ('force28', .28, 1., {}),
                    ('anchor7cm', .16, .8, dict(anchor_displacement_m=.07)),
                    ('kick_0p25', 0., 1., dict(kick_mps=.25)), ('kick_0p5', 0., 1., dict(kick_mps=.5))):
                if name == 'quiet' and bearing:
                    continue
                test = trial(args.package, [0., 0., 0.], bearing, fraction, duration, seed,
                             replay=sim, **optional_kwargs)
                test.update(optional_kwargs)
                results[name].append(test)
    summary = {name: dict(n=len(rows), survived=sum(not row['fell'] for row in rows),
                          returned_to_stance=sum(row['released_and_settled'] for row in rows),
                          directional_step_and_stance=sum(row['step_and_final_stance'] for row in rows),
                          unloaded_foot=sum(row['unloaded_either_foot'] for row in rows))
               for name, rows in results.items()}
    checkpoint = json.loads((args.package / 'manifest.json').read_text())['checkpoint_sha256']
    report = dict(controller='fixed_default_pd' if args.fixed_pd else args.package.name,
                  checkpoint_sha256=None if args.fixed_pd else checkpoint, plant_sha256=sha256(plant),
                  protocol='Nominal paired symmetric flat MuJoCo, held-out seeds 103/287. '
                           'Directional step >=3cm in loading interval; impulses scored for 1s; '
                           'final stance checked three seconds after loading interval.',
                  summary=summary, trials=results)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
