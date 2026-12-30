#!/usr/bin/env python3
"""Fit A1 paddle contact parameters by kinematically replaying real contacts.

The robot q/dq trajectory is imposed at every 2 ms MuJoCo step, isolating the
ball-paddle contact from actuator-model error.  Candidate restitution values
are converted to direct-format MuJoCo solref damping through an independent
fixed-wall impact probe.  Grid scores are reported separately for the fitting
and held-out sessions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np


GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)
DEFAULT_E = (0.65, 0.70, 0.75, 0.80, 0.85)
DEFAULT_MU = (0.10, 0.20, 0.35, 0.50, 0.70)
DEFAULT_STIFFNESS = (50000.0, 90000.0, 150000.0)


def _parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(value.strip()) for value in text.split(",") if value.strip())


def _probe_restitution(stiffness: float, damping: float, speed: float = 3.0) -> float:
    xml = f"""
<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="paddle" type="box" pos="0 0 0" size="0.01 0.5 0.5"/>
    <body pos="-0.12 0 0">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.02" mass="0.0034"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="ball" geom2="paddle" solref="{-stiffness} {-damping}"
          solimp="0.95 0.99 0.001" margin="0.001"
          friction="0.1 0.1 0.005 0.0001 0.0001"/>
  </contact>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[:3] = (speed, 0.0, 0.0)
    touched = False
    for _ in range(200):
        mujoco.mj_step(model, data)
        touched = touched or bool(data.ncon)
        if touched and not data.ncon and data.qvel[0] < 0.0:
            return float(-data.qvel[0] / speed)
    return float("nan")


def _damping_for_restitution(stiffness: float, target_e: float) -> tuple[float, float]:
    low, high = 0.1, 400.0
    for _ in range(28):
        middle = 0.5 * (low + high)
        measured = _probe_restitution(stiffness, middle)
        if measured > target_e:
            low = middle
        else:
            high = middle
    damping = 0.5 * (low + high)
    return damping, _probe_restitution(stiffness, damping)


def _pair_index(model: mujoco.MjModel, first_geom: int, second_geom: int) -> int:
    target = {int(first_geom), int(second_geom)}
    for index in range(model.npair):
        if {int(model.pair_geom1[index]), int(model.pair_geom2[index])} == target:
            return index
    raise KeyError("explicit ball-paddle contact pair not found")


def _interp(time_s: float, source_t: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.array(
        [np.interp(time_s, source_t, values[:, axis]) for axis in range(values.shape[1])],
        dtype=np.float64,
    )


def _has_pair_contact(data: mujoco.MjData, first_geom: int, second_geom: int) -> bool:
    target = {int(first_geom), int(second_geom)}
    for index in range(data.ncon):
        contact = data.contact[index]
        if {int(contact.geom1), int(contact.geom2)} == target:
            return True
    return False


def _simulate_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    a1_scene: Any,
    episode: dict[str, Any],
    pair_index: int,
    ball_geom: int,
    paddle_geom: int,
    stiffness: float,
    damping: float,
    friction: float,
) -> dict[str, Any]:
    mujoco.mj_resetData(model, data)
    a1_scene.reset_robot_qpos(model, data)
    model.pair_solref[pair_index, :2] = (-stiffness, -damping)
    model.pair_friction[pair_index, :2] = friction

    joint_names = [f"r{i}" for i in range(1, 8)]
    qaddrs = [a1_scene.joint_qpos_addr(model, name) for name in joint_names]
    daddrs = [a1_scene.joint_dof_addr(model, name) for name in joint_names]
    joint_t = np.asarray(episode["joint_rel_time_s"], dtype=np.float64)
    joint_q = np.asarray(episode["actual_q_rad"], dtype=np.float64)
    joint_dq = np.asarray(episode["actual_dq_rad_s"], dtype=np.float64)

    start_t = float(episode["initial_rel_time_s"])
    a1_scene.set_ball_state(
        model,
        data,
        np.asarray(episode["initial_ball_pos_m"], dtype=np.float64),
        np.asarray(episode["initial_ball_vel_mps"], dtype=np.float64),
    )
    qadr, vadr = a1_scene.ball_addresses(model)
    del qadr

    time_s = start_t
    end_t = 0.12
    first_contact_t = float("nan")
    last_contact_t = float("nan")
    post_velocity = None
    contact_seen = False
    while time_s <= end_t + 1e-12:
        q = _interp(time_s, joint_t, joint_q)
        dq = _interp(time_s, joint_t, joint_dq)
        for qaddr, daddr, qvalue, dqvalue in zip(qaddrs, daddrs, q, dq):
            data.qpos[qaddr] = qvalue
            data.qvel[daddr] = dqvalue
        mujoco.mj_forward(model, data)
        touching = _has_pair_contact(data, ball_geom, paddle_geom)
        if touching:
            if not contact_seen:
                first_contact_t = time_s
            contact_seen = True
            last_contact_t = time_s
        elif contact_seen and post_velocity is None and time_s >= last_contact_t + 0.012:
            post_velocity = data.qvel[vadr : vadr + 3].copy()
            post_velocity -= GRAVITY * (time_s - last_contact_t)
        mujoco.mj_step(model, data)
        time_s += float(model.opt.timestep)

    if post_velocity is None and contact_seen:
        post_velocity = data.qvel[vadr : vadr + 3].copy()
        post_velocity -= GRAVITY * max(0.0, time_s - last_contact_t)
    observed = np.asarray(episode["outgoing_vel_at_contact_mps"], dtype=np.float64)
    if post_velocity is None:
        error = np.full(3, np.nan)
    else:
        error = post_velocity - observed
    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "contact": int(contact_seen),
        "first_contact_t_s": first_contact_t,
        "last_contact_t_s": last_contact_t,
        "pred_vx": float(post_velocity[0]) if post_velocity is not None else float("nan"),
        "pred_vy": float(post_velocity[1]) if post_velocity is not None else float("nan"),
        "pred_vz": float(post_velocity[2]) if post_velocity is not None else float("nan"),
        "obs_vx": float(observed[0]),
        "obs_vy": float(observed[1]),
        "obs_vz": float(observed[2]),
        "err_vx": float(error[0]),
        "err_vy": float(error[1]),
        "err_vz": float(error[2]),
    }


def _score(rows: list[dict[str, Any]], split: str) -> dict[str, float]:
    selected = [row for row in rows if row["split"] == split]
    hits = [row for row in selected if row["contact"]]
    if not selected or not hits:
        return {
            "episodes": float(len(selected)),
            "contacts": float(len(hits)),
            "contact_rate": 0.0,
            "rmse_vx": float("inf"),
            "rmse_vy": float("inf"),
            "rmse_vz": float("inf"),
            "rmse_vxyz": float("inf"),
            "score": float("inf"),
        }
    errors = np.array(
        [[row["err_vx"], row["err_vy"], row["err_vz"]] for row in hits],
        dtype=np.float64,
    )
    axis_rmse = np.sqrt(np.mean(errors**2, axis=0))
    vector_rmse = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
    miss_fraction = 1.0 - len(hits) / len(selected)
    score = vector_rmse + 3.0 * miss_fraction
    return {
        "episodes": float(len(selected)),
        "contacts": float(len(hits)),
        "contact_rate": float(len(hits) / len(selected)),
        "rmse_vx": float(axis_rmse[0]),
        "rmse_vy": float(axis_rmse[1]),
        "rmse_vz": float(axis_rmse[2]),
        "rmse_vxyz": vector_rmse,
        "score": score,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--restitution", default=",".join(map(str, DEFAULT_E)))
    parser.add_argument("--friction", default=",".join(map(str, DEFAULT_MU)))
    parser.add_argument("--stiffness", default=",".join(map(str, DEFAULT_STIFFNESS)))
    args = parser.parse_args()

    payload = json.loads(args.episodes.read_text(encoding="utf-8"))
    episodes = payload["episodes"]
    if not episodes:
        raise RuntimeError("episode file is empty")

    script_dir = Path(__file__).resolve().parent
    sim2sim_dir = script_dir.parents[1] / "sim2sim"
    sys.path.insert(0, str(sim2sim_dir))
    import a1_scene  # pylint: disable=import-error,import-outside-toplevel

    model, data, scene_path = a1_scene.load_scene(args.scene or a1_scene.DEFAULT_SCENE_XML)
    ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    paddle_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "paddle_blade")
    pair_index = _pair_index(model, ball_geom, paddle_geom)

    restitution_values = _parse_floats(args.restitution)
    friction_values = _parse_floats(args.friction)
    stiffness_values = _parse_floats(args.stiffness)
    calibration: dict[tuple[float, float], tuple[float, float]] = {}
    for stiffness in stiffness_values:
        for restitution in restitution_values:
            calibration[(stiffness, restitution)] = _damping_for_restitution(stiffness, restitution)

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    total = len(stiffness_values) * len(restitution_values) * len(friction_values)
    config_index = 0
    for stiffness in stiffness_values:
        for restitution in restitution_values:
            damping, probe_e = calibration[(stiffness, restitution)]
            for friction in friction_values:
                config_index += 1
                rows = [
                    _simulate_episode(
                        model,
                        data,
                        a1_scene,
                        episode,
                        pair_index,
                        ball_geom,
                        paddle_geom,
                        stiffness,
                        damping,
                        friction,
                    )
                    for episode in episodes
                ]
                train = _score(rows, "train")
                validation = _score(rows, "validation")
                config_id = f"k{int(stiffness)}_e{restitution:.2f}_mu{friction:.2f}"
                record: dict[str, Any] = {
                    "config_id": config_id,
                    "stiffness": stiffness,
                    "damping": damping,
                    "target_restitution": restitution,
                    "probe_restitution": probe_e,
                    "friction": friction,
                }
                for prefix, scores in (("train", train), ("validation", validation)):
                    record.update({f"{prefix}_{key}": value for key, value in scores.items()})
                summary_rows.append(record)
                for row in rows:
                    detail_rows.append({"config_id": config_id, **row})
                print(
                    f"[fit] {config_index:02d}/{total} {config_id} "
                    f"train={train['score']:.3f} val={validation['score']:.3f} "
                    f"hit={train['contact_rate']:.2f}/{validation['contact_rate']:.2f}",
                    flush=True,
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "grid_summary.csv"
    detail_path = args.output_dir / "episode_predictions.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)

    finite = [row for row in summary_rows if np.isfinite(row["validation_score"])]
    finite.sort(key=lambda row: (row["validation_score"], row["train_score"]))
    result = {
        "schema": "a1_mujoco_paddle_contact_grid_v1",
        "scene": str(Path(scene_path).resolve()),
        "episode_file": str(args.episodes.resolve()),
        "candidate_count": len(summary_rows),
        "best_by_validation": finite[:10],
    }
    (args.output_dir / "fit_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[fit] summary -> {summary_path}")
    print(f"[fit] details -> {detail_path}")
    if finite:
        best = finite[0]
        print(
            "[fit] best validation: "
            f"e={best['target_restitution']:.2f} mu={best['friction']:.2f} "
            f"k={best['stiffness']:.0f} val_score={best['validation_score']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
