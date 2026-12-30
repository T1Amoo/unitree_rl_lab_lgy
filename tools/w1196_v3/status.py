"""Read live V3 progress and training quality; no Isaac imports or mutations."""

import datetime
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
control = root / "logs/w1196_v3_control"
state = json.loads((control / "status.json").read_text())
log = control / "train.log"
with log.open("rb") as stream:
    stream.seek(max(0, log.stat().st_size - 512_000))
    tail = re.sub(r"\x1b\[[0-9;]*m", "", stream.read().decode(errors="replace"))
iterations = re.findall(r"Learning iteration (\d+)/(\d+)", tail)
if iterations:
    state["last_reported_iteration_index"] = int(iterations[-1][0])
    state["completed_updates"] = int(iterations[-1][0]) + 1
for label in ("Mean reward", "Mean episode length", "Mean action noise std",
              "Episode_Termination/time_out", "Episode_Termination/bad_orientation",
              "Episode_Termination/base_height", "Episode_Reward/standing_joint_pos",
              "Episode_Reward/standing_joint_vel", "Episode_Reward/standing_feet_contact"):
    values = re.findall(re.escape(label) + r":\s*([-+\d.eE]+)", tail)
    if values:
        state[label] = float(values[-1])
if "Mean episode length" in state:
    state["mean_episode_seconds"] = state["Mean episode length"] * 0.02
times = [float(t) for t in re.findall(r"Iteration time:\s*([\d.]+)s", tail)][-50:]
if iterations and times:
    state["mean_recent_iteration_seconds"] = sum(times) / len(times)
    remaining = max(0, state["target_updates"] - state["completed_updates"])
    state["estimated_remaining_hours"] = remaining * state["mean_recent_iteration_seconds"] / 3600
pid = state.get("pid")
try:
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    state["process_alive"] = (boot == state["boot_id"] and fields[0] != "Z"
                              and fields[19] == str(state["process_start_ticks"]) and argv == state["argv"])
except (FileNotFoundError, ProcessLookupError):
    state["process_alive"] = False
state["checked_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
state["log_updated_utc"] = datetime.datetime.fromtimestamp(log.stat().st_mtime, datetime.timezone.utc).isoformat()
runs = sorted((root / "logs/rsl_rl/w1196_v3_stand_walk_implicit").glob("*_v3_scratch_seed42"))
if runs:
    state["run_dir"] = str(runs[-1])
    checkpoints = list(runs[-1].glob("model_*.pt"))
    if checkpoints:
        checkpoint = max(checkpoints, key=lambda p: int(p.stem.split("_")[-1]))
        state["latest_checkpoint"] = str(checkpoint)
        state["checkpoint_bytes"] = checkpoint.stat().st_size
print(json.dumps(state, indent=2, ensure_ascii=False))
