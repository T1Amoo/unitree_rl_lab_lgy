"""Check V14 sole clearance through sidestep starts, direct reversals, releases and restarts."""
import argparse
import json
from pathlib import Path
import tempfile

import mujoco
import numpy as np
import torch

from evaluate_foot_clearance import ClearanceReplay, export, sample, set_training_stress


SPEED = .25
PHYSICS_DT = .005
FLOOR = .02
TARGET = .03
SEEDS = (2441, 2819, 3251, 3677, 4057, 4519)
SEGMENTS = (("start", 1, 3.), ("reverse", -1, 4.), ("release", 0, 2.),
            ("restart", 1, 3.), ("second_release", 0, 2.))
GEOMETRIES = ("projected", "capsule3d")


def geometry_statistics(values):
    return dict(min_m=float(np.min(values)), at_or_below_2cm=int(np.count_nonzero(values <= FLOOR)),
                above_3cm=int(np.count_nonzero(values > TARGET)))


def roll_segment(sim, pairs, sides, vy, duration):
    sim.command[:] = [0., vy, 0.]
    rows = []
    sim.substep_index = 0

    def record(state):
        rows.append(sample(state, pairs, sides)[2:])

    sim.substep_sample = record
    try:
        for _ in range(round(duration / sim.policy.step_dt)):
            sim.step()
            record(sim)
            if sim.fallen:
                break
    finally:
        sim.substep_sample = None
    data = np.asarray(rows)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite sole geometry during a sidestep transition")
    ticks = len(data) // sim.policy.decimation
    states = np.asarray(sim.rows[-ticks:])
    command_ok = bool(np.allclose(states[:, 1:4], [0., vy, 0.], rtol=0., atol=1.e-6))
    return dict(command_vy=vy, effective_command_matched=command_ok, frames=len(data),
                mean_actual_vy=float(states[:, 5].mean()), fell=bool(sim.fallen),
                contacts=int(data[:, 2].sum()), projected=geometry_statistics(data[:, 0]),
                capsule3d=geometry_statistics(data[:, 1]))


def trial(sim, pairs, sides, condition, seed, prelude, sign, matched_j6=False):
    draws = (set_training_stress(sim, seed, matched_j6) if condition == "train"
             else sim.set_condition(condition, seed, 1.))
    sim.reset()
    sim.command.fill(0.)
    for _ in range(round(1. / PHYSICS_DT)):
        sim.apply_target()
        mujoco.mj_step(sim.model, sim.data)
    sim.data.qpos[sim.qpos] += np.random.default_rng(seed).uniform(-.006, .006, 12)
    mujoco.mj_forward(sim.model, sim.data)
    stages = {}
    result = dict(seed=seed, first_vy=sign * SPEED, zero_prelude_s=prelude,
                  perturbations=draws, segments=stages, prelude_fall=False)
    for _ in range(round(prelude / sim.policy.step_dt)):
        sim.step()
        if sim.fallen:
            result["prelude_fall"] = True
            return result
    last_vy = 0.
    for name, multiplier, duration in SEGMENTS:
        vy = sign * multiplier * SPEED
        # A release is attributed to the direction before the joystick returned to zero.
        direction = "left" if (vy or last_vy) > 0 else "right"
        key = name + "_" + direction
        stages[key] = roll_segment(sim, pairs, sides, vy, duration)
        if stages[key]["fell"]:
            break
        last_vy = vy
    return result


def grade(trials, condition):
    reasons, stages = [], {}
    for record in trials:
        if record["prelude_fall"]:
            reasons.append(f"{condition}: zero prelude fall, seed={record['seed']}, first_vy={record['first_vy']}")
    for stage, _, duration in SEGMENTS:
        expected = len(SEEDS) * round(duration / PHYSICS_DT)
        for direction in ("left", "right"):
            key = stage + "_" + direction
            cases = [r["segments"][key] for r in trials if key in r["segments"]]
            n = sum(r["frames"] for r in cases)
            errors = []
            stats = dict(frames=n, expected_frames=expected, trials=len(cases),
                         contacts=sum(r["contacts"] for r in cases), falls=sum(r["fell"] for r in cases))
            if len(cases) != len(SEEDS) or n != expected:
                errors.append("incomplete phase")
            if stats["contacts"] or stats["falls"]:
                errors.append("foot contact or fall")
            if not all(r["effective_command_matched"] for r in cases):
                errors.append("effective command mismatch")
            if n:
                for geom in GEOMETRIES:
                    above = sum(r[geom]["above_3cm"] for r in cases)
                    at_floor = sum(r[geom]["at_or_below_2cm"] for r in cases)
                    stats[geom] = dict(min_m=min(r[geom]["min_m"] for r in cases),
                                       at_or_below_2cm=at_floor, above_3cm_fraction=above / n,
                                       worst_trial_above_3cm_fraction=min(r[geom]["above_3cm"] / r["frames"] for r in cases))
                    if at_floor or above * 100 < 95 * n:
                        errors.append(f"{geom}: {at_floor} frames <=2cm, {above/n:.2%} >3cm")
            reasons.extend(f"{condition}/{key}: {why}" for why in errors)
            stages[key] = stats
    return stages, reasons


def evaluate(package, matched_j6=False):
    manifest = json.loads((package / "manifest.json").read_text())
    sim = ClearanceReplay(package, physics_samples=True)
    if not np.isclose(sim.model.opt.timestep, PHYSICS_DT) or not np.isclose(sim.policy.step_dt, .02):
        raise ValueError("Unexpected V14 physics or policy timestep")
    pairs = [(int(l), int(r)) for l in sim.soles[0] for r in sim.soles[1]]
    sides = {geom: i for i, foot in enumerate(sim.soles) for geom in foot}
    output = dict(protocol="V14_lateral025_transitions_v1", iteration=manifest["iteration"],
                  sha=manifest["checkpoint_sha256"], plant_sha256=sim.dep["pace_parameters_sha256"],
                  speed=SPEED, physics_dt_s=PHYSICS_DT, policy_dt_s=sim.policy.step_dt,
                  schedule=SEGMENTS, minimum_gap_m_exclusive=FLOOR, target_gap_m_exclusive=TARGET,
                  minimum_target_fraction=.95, seeds=SEEDS, results={}, trials={}, reasons=[])
    if matched_j6:
        output["matched_j6"] = True
    for condition in ("nominal", "train"):
        records = [trial(sim, pairs, sides, condition, seed, 1.8 + .1 * i, sign, matched_j6)
                   for i, seed in enumerate(SEEDS) for sign in (1, -1)]
        stats, errors = grade(records, condition)
        output["results"][condition] = stats
        output["trials"][condition] = records
        output["reasons"].extend(errors)
    output["eligible"] = not output["reasons"]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--package", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched-j6", action="store_true", help="Test J6-only offsets for both archived and current policies")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="v14-transition-") as tmp:
        package = args.package
        if args.checkpoint:
            package = Path(tmp) / "package"
            export(args.checkpoint, package)
        output = evaluate(package, args.matched_j6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)


if __name__ == "__main__":
    main()
