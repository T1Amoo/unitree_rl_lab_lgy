"""Inspect the local original-V2 continuation, including current quality metrics."""

import datetime
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
control = root / "logs/w1196_v2_local_control"
state = json.loads((control / "status.json").read_text())
log = control / "train.log"
with log.open("rb") as stream:
    stream.seek(max(0, log.stat().st_size - 512_000))
    tail = re.sub(r"\x1b\[[0-9;]*m", "", stream.read().decode(errors="replace"))
iterations = re.findall(r"Learning iteration (\d+)/(\d+)", tail)
if iterations:
    state["last_reported_iteration_index"] = int(iterations[-1][0])
    state["local_updates"] = state["last_reported_iteration_index"] - state["source_iteration"]
for label in ("Mean reward", "Mean episode length", "Mean action noise std",
              "Episode_Termination/time_out", "Episode_Termination/bad_orientation",
              "Episode_Termination/base_height"):
    values = re.findall(re.escape(label) + r":\s*([-+\d.eE]+)", tail)
    if values:
        state[label] = float(values[-1])
if "Mean episode length" in state:
    state["mean_episode_seconds"] = state["Mean episode length"] * .02
times = [float(t) for t in re.findall(r"Iteration time:\s*([\d.]+)s", tail)][-50:]
if times and iterations:
    state["mean_recent_iteration_seconds"] = sum(times) / len(times)
    state["estimated_remaining_hours"] = max(0, state["target_global_iterations"] - 1 - state["last_reported_iteration_index"]) * sum(times) / len(times) / 3600
pid = state["pid"]
try:
    fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    state["process_alive"] = (Path("/proc/sys/kernel/random/boot_id").read_text().strip() == state["boot_id"]
                              and fields[0] != "Z" and fields[19] == str(state["process_start_ticks"])
                              and argv == state["argv"])
except (FileNotFoundError, ProcessLookupError):
    state["process_alive"] = False
state["checked_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
state["log_updated_utc"] = datetime.datetime.fromtimestamp(log.stat().st_mtime, datetime.timezone.utc).isoformat()
runs = sorted((root / "logs/rsl_rl/w1196_v2_colleague_implicit").glob("*_v2_local_from9000_seed42"))
if runs:
    state["run_dir"] = str(runs[-1])
    checkpoints = list(runs[-1].glob("model_*.pt"))
    if checkpoints:
        state["latest_checkpoint"] = str(max(checkpoints, key=lambda p: int(p.stem.split("_")[-1])))
print(json.dumps(state, indent=2, ensure_ascii=False))
