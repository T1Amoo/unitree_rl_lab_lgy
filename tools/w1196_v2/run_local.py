"""Supervise one local continuation of the original V2, preserving its artifacts."""

import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "logs/w1196_v2_local_control"
CHECKPOINT = ROOT / "logs/rsl_rl/w1196_v2_colleague_implicit/2026-11-04_11-05-44_v2_seed42/model_9000.pt"


def main():
    assert Path(sys.prefix).name == "biped"
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == "b05a69631dfc0f57895da875436ebc1dd13b8c375457cbe0ded63746b271878c"
    original = json.loads((ROOT / "reports/w1196_v2/manifest.json").read_text())
    for relative, expected in original["sha256"].items():
        if relative.startswith("source/"):
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    CONTROL.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "tools/w1196_v2/resume_original.py", "--checkpoint", str(CHECKPOINT),
               "--num_envs", "2048", "--max_iterations", "50000", "--headless", "--device", "cuda:0"]
    state = {"status": "starting", "argv": command, "cwd": str(ROOT),
             "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
             "num_envs": 2048, "source_iteration": 9000, "target_global_iterations": 50000,
             "original_v2_objective": True, "log": str(CONTROL / "train.log")}
    with (CONTROL / "launch.json").open("x") as stream:
        json.dump(state, stream, indent=2)

    def save():
        temp = CONTROL / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(CONTROL / "status.json")

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    with (CONTROL / "train.log").open("x") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        state.update(status="running", pid=proc.pid,
                     process_start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split(") ", 1)[1].split()[19])
        save()
        code = proc.wait()
    completed = code == 0 and "[COMPLETED] Original V2 global iteration 49999" in (CONTROL / "train.log").read_text(errors="replace")
    state.update(status="completed" if completed else "failed", return_code=code,
                 ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()


if __name__ == "__main__":
    main()
