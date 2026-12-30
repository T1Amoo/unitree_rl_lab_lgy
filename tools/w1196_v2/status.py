"""Read current progress without importing Isaac or loading the policy."""

import datetime
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
control = root / "logs/w1196_v2_control"
continuation = root / "logs/w1196_v2_stop_control"
if (continuation / "status.json").exists():
    control = continuation
state = json.loads((control / "status.json").read_text())
log = control / "train.log"
with log.open("rb") as stream:
    stream.seek(max(0, log.stat().st_size - 512_000))
    tail = re.sub(r"\x1b\[[0-9;]*m", "", stream.read().decode(errors="replace"))
iterations = re.findall(r"Learning iteration (\d+)/(\d+)", tail)
if iterations:
    state["last_reported_iteration_index"] = int(iterations[-1][0])
    state["completed_updates"] = int(iterations[-1][0]) + 1
for label in ("Mean reward", "Mean episode length", "Iteration time", "ETA",
              "Curriculum/lin_vel_cmd_levels", "Metrics/base_velocity/error_vel_xy"):
    values = re.findall(re.escape(label) + r":\s*([^\n]+)", tail)
    if values:
        state[label] = values[-1].strip()
pid = state.get("pid")
try:
    same_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip() == state["boot_id"]
    same_process = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[19] == state["process_start_ticks"]
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    state["process_alive"] = same_boot and same_process and argv == state["argv"]
except FileNotFoundError:
    state["process_alive"] = False
state["log_updated_utc"] = datetime.datetime.fromtimestamp(log.stat().st_mtime, datetime.timezone.utc).isoformat()
pattern = "*_v2_stop_from9000_seed42" if control == continuation else "*_v2_seed42"
runs = sorted((root / "logs/rsl_rl/w1196_v2_colleague_implicit").glob(pattern))
if runs:
    state["run_dir"] = str(runs[-1])
    checkpoints = list(runs[-1].glob("model_*.pt"))
    if checkpoints:
        checkpoint = max(checkpoints, key=lambda p: int(p.stem.split("_")[-1]))
        state["latest_checkpoint"] = str(checkpoint)
        state["checkpoint_bytes"] = checkpoint.stat().st_size
print(json.dumps(state, indent=2, ensure_ascii=False))
