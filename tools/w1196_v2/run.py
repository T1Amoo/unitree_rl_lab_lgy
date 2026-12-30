"""Start the frozen 50,000-update baseline from an activated biped environment.

Run once inside tmux. Existing launch metadata prevents accidental duplicate runs.
"""

import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "logs/w1196_v2_control"
MANIFEST = ROOT / "reports/w1196_v2/manifest.json"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_status(data):
    temporary = CONTROL / "status.tmp"
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(CONTROL / "status.json")


def main():
    manifest = json.loads(MANIFEST.read_text())
    assert Path(sys.prefix).name == "biped", sys.prefix
    assert sys.version.split()[0] == manifest["python"], sys.version
    for package, version in manifest["packages"].items():
        assert metadata.version(package) == version, package
    for relative, expected in manifest["sha256"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, f"Frozen source changed: {relative}"
    assert "legs-rl-lab" not in {d.metadata["Name"].lower().replace("_", "-") for d in metadata.distributions()}
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.environ["ISAACLAB_PATH"], text=True).strip() == manifest["isaaclab_commit"]
    CONTROL.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "tools/w1196_v2/train.py", "--task", "Unitree-W1196-Velocity-V2",
               "--headless", "--device", "cuda:0", "--num_envs", "4096", "--seed", "42",
               "--max_iterations", "50000", "--run_name", "v2_seed42"]
    state = {"status": "starting", "started_utc": now(), "cwd": str(ROOT), "argv": command,
             "hostname": os.uname().nodename,
             "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
             "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
             "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
             "log": str(CONTROL / "train.log"), "total_updates": 50000, "seed": 42, "num_envs": 4096}
    with (CONTROL / "launch.json").open("x") as handle:
        json.dump(state, handle, indent=2)
    # Record the exact source, including earlier local compatibility changes.
    with tarfile.open(CONTROL / "frozen_source.tar.gz", "w:gz") as archive:
        for relative in manifest["sha256"]:
            archive.add(ROOT / relative, arcname=relative, recursive=False)
        archive.add(MANIFEST, arcname=str(MANIFEST.relative_to(ROOT)), recursive=False)
    (CONTROL / "working_tree.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    versions = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    (CONTROL / "package_versions.json").write_text(json.dumps(versions, indent=2, sort_keys=True) + "\n")
    print(json.dumps(state, indent=2), flush=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with (CONTROL / "train.log").open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        state.update(status="running", pid=process.pid,
                     process_start_ticks=Path(f"/proc/{process.pid}/stat").read_text().split(") ", 1)[1].split()[19])
        write_status(state)
        return_code = process.wait()
    text = (CONTROL / "train.log").read_text(errors="replace")
    completed = return_code == 0 and "Learning iteration 49999/50000" in text
    state.update(status="completed" if completed else "failed", return_code=return_code, ended_utc=now())
    write_status(state)
    raise SystemExit(0 if completed else (return_code or 1))


if __name__ == "__main__":
    main()
