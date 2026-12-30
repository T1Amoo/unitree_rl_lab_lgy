"""Evaluate a fixed W1196 package at zero command and during walk-stop transitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim2sim import Replay


def evaluate(run, output, name, segments):
    replay = Replay(run)
    end = 0.
    schedule = []
    completed = []
    for seconds, command in segments:
        start = end
        end += seconds
        schedule.append({"start": start, "end": end, "command": command})
        command = np.asarray(command, dtype=np.float32)
        if np.any(command < replay.policy.cmd_min) or np.any(command > replay.policy.cmd_max):
            raise ValueError("Evaluation command outside model ranges")
        replay.command[:] = command
        while replay.data.time + 1e-9 < end and not replay.fallen:
            replay.step()
        rows = np.asarray(replay.rows)
        # Only report the tail of the current segment, excluding the requested 1.2 s fade.
        selected = rows[(rows[:, 0] > max(start+1.5, replay.data.time-5.)) & (rows[:, 0] <= end+1e-8)]
        record = {"requested_start": start, "requested_end": end, "command": command.tolist(),
                  "completed": replay.data.time+1e-8 >= end, "measured_until": replay.data.time}
        if len(selected):
            contact = selected[:, 59:61] > 1.
            record.update(
                tail_seconds=float(selected[-1, 0]-selected[0, 0]),
                mean_velocity=selected[:, 4:7].mean(axis=0).tolist(),
                xy_displacement_m=float(np.linalg.norm(selected[-1, 7:9]-selected[0, 7:9])),
                joint_velocity_rms_rad_s=float(np.sqrt(np.mean(selected[:, 35:47]**2))),
                foot_height_range_m=np.ptp(selected[:, 61:63], axis=0).tolist(),
                double_support_fraction=float(np.mean(np.all(contact, axis=1))),
                foot_contact_switches=np.count_nonzero(np.diff(contact.astype(int),axis=0),axis=0).tolist(),
            )
        completed.append(record)
        if replay.fallen:
            break
    folder = output / name
    replay.save(folder)
    result = {"case": name, "schedule": schedule, "segments": completed, **replay.report(),
              "note": "Nominal flat-ground simulation; metrics describe this rollout, not hardware acceptance."}
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2)+"\n")
    if replay.rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = np.asarray(replay.rows)
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        axes[0].plot(rows[:,0], rows[:,1], "--", label="command vx")
        axes[0].plot(rows[:,0], rows[:,4], label="measured vx")
        axes[0].set_ylabel("velocity [m/s]")
        axes[1].plot(rows[:,0], np.sqrt(np.mean(rows[:,35:47]**2, axis=1)), label="joint speed RMS")
        axes[1].set_ylabel("joint speed [rad/s]")
        for index, side in enumerate(("R", "L")):
            axes[2].plot(rows[:,0], rows[:,61+index], label=side+" foot body height")
            axes[3].plot(rows[:,0], rows[:,59+index], label=side+" foot vertical force")
        axes[2].set_ylabel("height [m]")
        axes[3].set_ylabel("force [N]")
        for axis in axes:
            axis.grid(alpha=.25)
            axis.legend(loc="upper right")
            for segment in schedule[1:]:
                axis.axvline(segment["start"], color="gray", alpha=.35)
        axes[-1].set_xlabel("simulation time [s]")
        fig.suptitle(f"{Path(run).name}: {name}")
        fig.tight_layout()
        fig.savefig(folder / "stop_behavior.png", dpi=140)
        plt.close(fig)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [
        ("zero_command", [(20., [0., 0., 0.])]),
        ("walk_stop_restart", [(12., [.2, 0., 0.]), (15., [0., 0., 0.]),
                               (10., [.2, 0., 0.]), (15., [0., 0., 0.])]),
    ]
    results = [evaluate(args.run, args.output, name, segments) for name, segments in cases]
    (args.output / "summary.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
