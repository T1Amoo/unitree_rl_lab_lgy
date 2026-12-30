"""Measure W1196 lateral walking sole clearance in paired flat MuJoCo trials."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from evaluate_continuation import SEEDS_AND_PHASES, PhysicalTargetDelay, StressReplay, export
from evaluate_stand_pose import lateral_foot_distances_cm


SEEDS = (*SEEDS_AND_PHASES, (1607, 1.84), (1801, 1.94), (1913, 2.02))
METRICS = ("link_width", "sole_lateral_projected", "conservative_rect_gap", "geom_3d_gap")
THRESHOLDS = (0, .01, .02, .025, .03, .035, .04, .05, .06, .08, .10, .12)


def sample(sim, pairs, side):
    width_cm, lateral_cm = lateral_foot_distances_cm(sim, sim.soles)
    # Match the training reward's XY separating-axis approximation without using Isaac.
    feet = sim.feet
    pos = sim.data.xpos[feet, :2]
    u = sim.data.xmat[feet].reshape(2, 3, 3)[:, :2, 0].copy()
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.e-6)
    v = np.column_stack((-u[:, 1], u[:, 0]))
    axes = np.vstack((u, v))
    centers = pos + .055 * u
    half_extents = .105 * abs(axes @ u.T) + .045 * abs(axes @ v.T)
    rect_gap = max(abs(axes @ (centers[1] - centers[0])) - half_extents.sum(axis=1))
    shape_distance = min(mujoco.mj_geomDistance(sim.model, sim.data, l, r, 1., None) for l, r in pairs)
    contact = any(c.geom1 in side and c.geom2 in side and side[c.geom1] != side[c.geom2]
                  for c in sim.data.contact)
    return width_cm / 100., lateral_cm / 100., rect_gap, shape_distance, contact


def set_training_stress(sim, seed, matched_j6=False):
    """Apply J6 offsets and independent delays, optionally matching an archived wider training distribution."""
    names = sim.dep["joint_names"]
    delays = sim.dep["command_delay_randomization"]
    zeros = sim.dep["encoder_zero_bias_randomization"]
    groups = list(delays["groups"].values())
    j6 = {"joint_L6", "joint_R6"}
    zero_range = zeros["range_rad"]
    if matched_j6 and set(zeros["joints"]) != j6:
        # The original parent assigned J5 its own range and J6 the same
        # additional ±1° range as J1–4. Hold the other offsets at zero in this replay.
        if not (set(zeros["joints"]) == {"joint_L5", "joint_R5"}
                and set(zeros.get("additional_joints", [])) == set(names) - set(zeros["joints"])
                and j6 <= set(zeros["additional_joints"])):
            raise ValueError("No compatible archived J6 bias distribution for matched replay")
        zero_range = zeros["additional_range_rad"]
    elif set(zeros["joints"]) != j6:
        raise ValueError("Expected an exported J6-only offset profile")
    fine = sim.dep.get('v17_contract', {}).get('millisecond_ankle_pairs', False)
    bounds = delays["extra_delay_steps"]
    if fine:
        if bounds != [0,20] or delays["physics_dt"] != .001 or sim.model.opt.timestep != .005:
            raise ValueError("Unexpected training/benchmark time bases")
        bounds = [0,4]  # The matched historical benchmark uses 5 ms ticks for every policy.
    if not (len(groups) == len(names) and all(len(g) == 1 for g in groups)
            and {g[0] for g in groups} == set(names)
            and delays["mode"] == "fitted_plus_extra" and delays["independent_groups"]
            and bounds == [0, 4] and (fine or delays["physics_dt"] == sim.model.opt.timestep)
            and delays["resample"] == zeros["resample"] == "episode_reset"
            and zeros["distribution"] == "uniform" and zeros["independent_per_joint"]
            and np.allclose(np.degrees(zero_range), [-1., 1.])
            and zeros["observation"] == "q_physical_plus_bias"
            and zeros["target"] == "q_encoder_minus_bias"):
        raise ValueError("Expected twelve independent extra delays and independent J6-only offsets of ±1 degree")
    low, high = bounds
    extra = np.random.default_rng([seed, 31]).integers(low, high + 1, len(names))
    draw = np.random.default_rng([seed, 37]).uniform(*zero_range, len(names))
    bias = np.where(np.isin(names, sorted(j6)), draw, 0.).astype(np.float32)
    sim.encoder_bias = bias
    sim.command_delay = PhysicalTargetDelay(sim.nominal_steps + extra, bias)
    return dict(extra_delay_steps=extra.tolist(), encoder_bias_rad=bias.tolist())


class ClearanceReplay(StressReplay):
    """Inspect inter-policy states on a scratch MjData without affecting physics or inference."""

    def __init__(self, package, physics_samples):
        self.substep_sample = None
        super().__init__(package)
        self.physics_samples = physics_samples
        if physics_samples:
            self.geometry = SimpleNamespace(model=self.model, data=mujoco.MjData(self.model),
                                            base=self.base, soles=self.soles, feet=self.feet)

    def apply_target(self):
        if self.substep_sample is not None:
            # Self.step calls apply_target before every physics step. The policy-boundary
            # sample is already taken directly from the live state by trial().
            if self.substep_index % self.policy.decimation:
                self.geometry.data.qpos[:] = self.data.qpos
                mujoco.mj_fwdPosition(self.model, self.geometry.data)
                self.substep_sample(self.geometry)
            self.substep_index += 1
        super().apply_target()


def strict_counts(gaps):
    return dict(n_at_or_below_2cm=int(np.count_nonzero(gaps <= .02)),
                n_above_3cm=int(np.count_nonzero(gaps > .03)))


def trial(sim, speed, condition, seed, prelude, pairs, side, matched_j6=False):
    draw = (set_training_stress(sim, seed, matched_j6) if condition == 'train'
            else sim.set_condition(condition, seed, 1.))
    sim.reset()
    sim.command.fill(0.)
    for _ in range(round(1. / sim.model.opt.timestep)):
        sim.apply_target()
        mujoco.mj_step(sim.model, sim.data)
    sim.data.qpos[sim.qpos] += np.random.default_rng(seed).uniform(-.006, .006, 12)
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(round(prelude / sim.policy.step_dt)):
        sim.step()
        if sim.fallen:
            return [], dict(seed=seed, prelude=prelude, frames=0, fell=True, stage="prelude", mean_vy=None, **draw)
    sim.command[:] = [0., speed, 0.]
    rows = []
    if sim.physics_samples:
        sim.substep_index = 0
        sim.substep_sample = lambda state: rows.append(sample(state, pairs, side))
    for tick in range(round(8. / sim.policy.step_dt)):
        sim.step()
        rows.append(sample(sim, pairs, side))
        if sim.fallen:
            break
    sim.substep_sample = None
    data = np.asarray(rows)
    command_rows = np.asarray(sim.rows)[-tick-1:]
    received = command_rows[:, 1:4]
    if not np.isfinite(data).all() or not np.isfinite(command_rows[:, 1:7]).all():
        raise ValueError('Nonfinite sidestep geometry, command or movement')
    result = dict(seed=seed, prelude=prelude, frames=len(rows), fell=bool(sim.fallen),
                  effective_command_all_ticks=bool(np.allclose(received, [0., speed, 0.], rtol=0., atol=1.e-6)),
                  actual_policy_ticks=len(received), effective_vy_range=[float(received[:,1].min()), float(received[:,1].max())],
                  strict_gaps={key: strict_counts(data[:, i]) for i, key in enumerate(METRICS) if i in (2, 3)},
                  gap3d_min=float(data[:, 3].min()), rectangle_gap_min=float(data[:, 2].min()),
                  lateral_gap_min=float(data[:, 1].min()), contacts=int(data[:, 4].sum()),
                  mean_vy=float(command_rows[:, 5].mean()), **draw)
    return rows, result


def evaluate(package, speed, condition, physics_samples=False, matched_j6=False):
    manifest = json.loads((package / "manifest.json").read_text())
    sim = ClearanceReplay(package, physics_samples)
    pairs = [(int(l), int(r)) for l in sim.soles[0] for r in sim.soles[1]]
    side = {geom: k for k, geoms in enumerate(sim.soles) for geom in geoms}
    out = dict(iteration=manifest["iteration"], sha=manifest["checkpoint_sha256"],
               plant_sha256=sim.dep["pace_parameters_sha256"], speed=speed, condition=condition,
               unit="m", duration_s=8., dt_s=sim.model.opt.timestep if physics_samples else sim.policy.step_dt,
               policy_dt_s=sim.policy.step_dt, physics_dt_s=sim.model.opt.timestep, results={})
    if matched_j6:
        out['matched_j6'] = True
    for direction, sign in (("left", 1), ("right", -1)):
        samples, trials = [], []
        for seed, prelude in SEEDS:
            rows, result = trial(sim, sign * speed, condition, seed, prelude, pairs, side, matched_j6)
            samples.extend(rows)
            trials.append(result)
        values = np.asarray(samples)
        metrics = {}
        if len(values):
            for i, key in enumerate(METRICS):
                series = values[:, i]
                metrics[key] = dict(min=float(series.min()), p05=float(np.percentile(series, 5)),
                                    median=float(np.median(series)),
                                    below={str(t): float(np.mean(series < t)) for t in THRESHOLDS})
        out["results"][direction] = dict(trials=trials, metrics=metrics, total_frames=len(values),
                                         sole_contact_frames=int(values[:, 4].sum()) if len(values) else 0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--package", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=.3)
    parser.add_argument("--condition", default="nominal", choices=("nominal", "delay", "bias", "combined", "train"))
    parser.add_argument("--matched-j6", action="store_true", help="Test J6-only offsets for both archived and current policies")
    parser.add_argument("--physics-samples", action="store_true", help="Inspect geometry at every physics tick")
    args = parser.parse_args()
    if args.matched_j6 and args.condition != "train":
        parser.error("--matched-j6 requires --condition train")
    if not 0 < args.speed <= .3:
        parser.error("Expected a lateral command in (0, 0.3] m/s")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="v14-lateral-clearance-") as tmp:
        package = args.package
        if args.checkpoint:
            package = Path(tmp) / "package"
            export(args.checkpoint, package)
        result = evaluate(package, args.speed, args.condition, args.physics_samples, args.matched_j6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, suffix=".tmp", delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)


if __name__ == "__main__":
    main()
