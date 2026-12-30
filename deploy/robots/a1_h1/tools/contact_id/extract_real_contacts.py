#!/usr/bin/env python3
"""Extract compact real ball-paddle contact episodes from sim2real CSV traces.

The wide recorder runs at 100 Hz while camera detections arrive near 60 Hz and
are repeated between frames.  This tool keeps unique camera frames, segments
single-ball tracks, detects a sustained x-velocity reversal in the calibrated
paddle zone, fits ballistic states on both sides of the reversal, and stores a
short synchronized q/dq window for kinematic MuJoCo replay.

It deliberately does not infer a material coefficient.  The output is a small
JSON contract consumed by ``fit_mujoco_contact.py`` so extraction and contact
fitting remain separately inspectable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)
TABLE_HEIGHT_M = 0.76
TRACK_GAP_S = 0.50


def _camera_contract(columns: set[str]) -> dict[str, str]:
    relative = {
        "seq": "camera_relative_seq",
        "recv": "camera_relative_recv_epoch_ns",
        "source": "camera_relative_source_local_ns",
        "x": "camera_relative_x",
        "y": "camera_relative_y",
        "z": "camera_relative_z",
    }
    if all(name in columns for name in relative.values()):
        return relative
    legacy = {
        "seq": "camera_seq",
        "recv": "camera_recv_epoch_ns",
        "source": "camera_source_ns",
        "x": "camera_x",
        "y": "camera_y",
        "z": "camera_z",
    }
    missing = [name for name in legacy.values() if name not in columns]
    if missing:
        raise ValueError(f"trace has no supported camera contract; missing {missing}")
    return legacy


def _fit_ballistic_state(
    times_s: np.ndarray,
    positions_m: np.ndarray,
    contact_time_s: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    dt = times_s - contact_time_s
    adjusted = positions_m - 0.5 * dt[:, None] ** 2 * GRAVITY
    design = np.column_stack((np.ones(len(dt)), dt))
    coeff = np.linalg.lstsq(design, adjusted, rcond=None)[0]
    fitted = design @ coeff + 0.5 * dt[:, None] ** 2 * GRAVITY
    rmse_m = float(np.sqrt(np.mean((fitted - positions_m) ** 2)))
    return coeff[0], coeff[1], rmse_m


def _reversal_index(times_s: np.ndarray, positions_m: np.ndarray) -> int | None:
    dt = np.diff(times_s)
    velocity = np.diff(positions_m, axis=0) / dt[:, None]
    good = (
        (dt > 0.005)
        & (dt < 0.050)
        & np.isfinite(velocity).all(axis=1)
        & (np.linalg.norm(velocity, axis=1) < 10.0)
    )
    incoming = np.flatnonzero(good & (velocity[:, 0] < -1.2))
    if len(incoming) < 2:
        return None
    for index in range(int(incoming[1]) + 1, len(velocity) - 2):
        if not np.all(good[index : index + 3]):
            continue
        if not np.all(velocity[index : index + 3, 0] > 1.0):
            continue
        contact_pos = positions_m[index : index + 4].mean(axis=0)
        if -1.50 <= contact_pos[0] <= -1.00 and 0.82 <= contact_pos[2] <= 1.40:
            return index
    return None


def _interp_rows(
    source_t: np.ndarray,
    values: np.ndarray,
    target_t: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [np.interp(target_t, source_t, values[:, axis]) for axis in range(values.shape[1])]
    )


def extract_trace(path: Path, split: str, table_height_m: float) -> list[dict[str, Any]]:
    header = set(pd.read_csv(path, nrows=0).columns)
    camera = _camera_contract(header)
    joint_columns = [f"actual_q_{i}" for i in range(1, 8)]
    velocity_columns = [f"actual_dq_{i}" for i in range(1, 8)]
    usecols = [
        "sample_epoch_ns",
        "policy_enable",
        *camera.values(),
        *joint_columns,
        *velocity_columns,
    ]
    data = pd.read_csv(path, usecols=usecols, low_memory=False)

    seq = data[camera["seq"]].fillna(0)
    unique = seq.gt(0) & seq.ne(seq.shift())
    frames = data.loc[unique].copy()
    frames = frames[frames.policy_enable.fillna(0).astype(float).gt(0.5)].copy()
    frames["source_s"] = frames[camera["source"]].astype(float) / 1e9
    frames["recv_s"] = frames[camera["recv"]].astype(float) / 1e9
    frames["track"] = (
        frames.recv_s.diff().isna() | frames.recv_s.diff().gt(TRACK_GAP_S)
    ).cumsum()

    joint_t = data.sample_epoch_ns.to_numpy(np.float64) / 1e9
    joint_q = data[joint_columns].to_numpy(np.float64)
    joint_dq = data[velocity_columns].to_numpy(np.float64)
    finite_joint = np.isfinite(joint_t) & np.isfinite(joint_q).all(axis=1) & np.isfinite(joint_dq).all(axis=1)
    joint_t = joint_t[finite_joint]
    joint_q = joint_q[finite_joint]
    joint_dq = joint_dq[finite_joint]

    episodes: list[dict[str, Any]] = []
    for track_id, group in frames.groupby("track"):
        if len(group) < 12:
            continue
        times = group.source_s.to_numpy(np.float64)
        positions = group[[camera["x"], camera["y"], camera["z"]]].to_numpy(np.float64)
        positions[:, 2] += table_height_m
        reversal = _reversal_index(times, positions)
        if reversal is None or reversal < 4 or len(positions) - reversal < 5:
            continue

        contact_time = 0.5 * (times[reversal] + times[reversal + 1])
        in_begin = max(0, reversal - 7)
        out_end = min(len(positions), reversal + 8)
        if reversal + 1 - in_begin < 4 or out_end - (reversal + 1) < 4:
            continue
        incoming_pos, incoming_vel, incoming_rmse = _fit_ballistic_state(
            times[in_begin : reversal + 1],
            positions[in_begin : reversal + 1],
            contact_time,
        )
        outgoing_pos, outgoing_vel, outgoing_rmse = _fit_ballistic_state(
            times[reversal + 1 : out_end],
            positions[reversal + 1 : out_end],
            contact_time,
        )
        if incoming_rmse > 0.060 or outgoing_rmse > 0.060:
            continue
        if not (1.0 < abs(incoming_vel[0]) < 9.0 and 0.3 < outgoing_vel[0] < 9.0):
            continue

        window_t = np.arange(-0.12, 0.121, 0.01, dtype=np.float64)
        absolute_window_t = contact_time + window_t
        if absolute_window_t[0] < joint_t[0] or absolute_window_t[-1] > joint_t[-1]:
            continue
        q_window = _interp_rows(joint_t, joint_q, absolute_window_t)
        dq_window = _interp_rows(joint_t, joint_dq, absolute_window_t)
        if not np.isfinite(q_window).all() or not np.isfinite(dq_window).all():
            continue

        start_dt = -0.08
        initial_pos = incoming_pos + incoming_vel * start_dt + 0.5 * GRAVITY * start_dt**2
        initial_vel = incoming_vel + GRAVITY * start_dt
        episodes.append(
            {
                "episode_id": f"{path.stem}:track_{int(track_id)}",
                "source_csv": str(path.resolve()),
                "split": split,
                "camera_contract": "relative" if camera["seq"].startswith("camera_relative") else "legacy",
                "camera_frames": int(len(group)),
                "contact_time_epoch_s": float(contact_time),
                "incoming_fit_rmse_m": incoming_rmse,
                "outgoing_fit_rmse_m": outgoing_rmse,
                "incoming_pos_at_contact_m": incoming_pos.tolist(),
                "incoming_vel_at_contact_mps": incoming_vel.tolist(),
                "outgoing_pos_at_contact_m": outgoing_pos.tolist(),
                "outgoing_vel_at_contact_mps": outgoing_vel.tolist(),
                "initial_rel_time_s": start_dt,
                "initial_ball_pos_m": initial_pos.tolist(),
                "initial_ball_vel_mps": initial_vel.tolist(),
                "joint_rel_time_s": window_t.tolist(),
                "actual_q_rad": q_window.tolist(),
                "actual_dq_rad_s": dq_window.tolist(),
            }
        )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--validation", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table-height-m", type=float, default=TABLE_HEIGHT_M)
    args = parser.parse_args()
    if not args.train or not args.validation:
        parser.error("at least one --train and one --validation trace are required")

    episodes: list[dict[str, Any]] = []
    for path in args.train:
        found = extract_trace(path, "train", args.table_height_m)
        print(f"[extract] train {path.name}: {len(found)} stable contacts", flush=True)
        episodes.extend(found)
    for path in args.validation:
        found = extract_trace(path, "validation", args.table_height_m)
        print(f"[extract] validation {path.name}: {len(found)} stable contacts", flush=True)
        episodes.extend(found)

    payload = {
        "schema": "a1_real_paddle_contact_episodes_v1",
        "table_height_m": float(args.table_height_m),
        "episodes": episodes,
        "counts": {
            "train": sum(row["split"] == "train" for row in episodes),
            "validation": sum(row["split"] == "validation" for row in episodes),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[extract] wrote {len(episodes)} episodes -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
