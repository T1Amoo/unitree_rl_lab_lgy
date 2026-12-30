"""Launch the authorized V2 continuation after the verified model_9000 handoff."""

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
CONTROL = ROOT / "logs/w1196_v2_stop_control"
MANIFEST = ROOT / "reports/w1196_v2_stop/manifest.json"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    manifest = json.loads(MANIFEST.read_text())
    assert Path(sys.prefix).name == "biped"
    assert sys.version.split()[0] == manifest["python"]
    for package, version in manifest["packages"].items():
        assert metadata.version(package) == version, package
    for relative, expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.environ["ISAACLAB_PATH"], text=True).strip() == manifest["isaaclab_commit"]
    handoff = json.loads((ROOT / "logs/w1196_v2_control/handoff_9000.json").read_text())
    assert handoff["status"] == "stopped_for_v2_finetune", handoff
    assert handoff["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    old_proc = Path(f"/proc/{handoff['source_pid']}")
    if old_proc.exists():
        assert (old_proc / "stat").read_text().split(") ", 1)[1].split()[0] == "Z", "Original process still present"
    checkpoint = Path(handoff["checkpoint"])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == handoff["checkpoint_sha256"]
    CONTROL.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "tools/w1196_v2/finetune.py", "--checkpoint", str(checkpoint),
               "--checkpoint_iteration", "9000", "--num_envs", "4096", "--seed", "42",
               "--max_iterations", "50000", "--run_name", "v2_stop_from9000_seed42",
               "--headless", "--device", "cuda:0"]
    state = {"status": "starting", "started_utc": now(), "cwd": str(ROOT), "argv": command,
             "boot_id": handoff["boot_id"], "source_checkpoint_sha256": handoff["checkpoint_sha256"],
             "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
             "log": str(CONTROL / "train.log"), "experiment_name": "w1196_v2_colleague_implicit",
             "source_iteration": 9000, "target_global_iterations": 50000, "num_envs": 4096}
    with (CONTROL / "launch.json").open("x") as stream:
        json.dump(state, stream, indent=2)
    with tarfile.open(CONTROL / "frozen_source.tar.gz", "w:gz") as archive:
        for relative in manifest["sha256"]:
            archive.add(ROOT / relative, arcname=relative, recursive=False)
        archive.add(MANIFEST, arcname=str(MANIFEST.relative_to(ROOT)), recursive=False)

    def save():
        tmp = CONTROL / "status.tmp"
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(CONTROL / "status.json")

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with (CONTROL / "train.log").open("x") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        state.update(status="running", pid=proc.pid,
                     process_start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split(") ", 1)[1].split()[19])
        save()
        previous_status = ROOT / "logs/w1196_v2_control/status.json"
        previous = json.loads(previous_status.read_text())
        previous.update(status="stopped_for_v2_finetune", handoff_checkpoint=str(checkpoint),
                        continuation_control=str(CONTROL))
        previous_status.write_text(json.dumps(previous, indent=2) + "\n")
        code = proc.wait()
    completed = code == 0 and "[COMPLETED] V2 global iteration 49999" in (CONTROL / "train.log").read_text(errors="replace")
    state.update(status="completed" if completed else "failed", return_code=code, ended_utc=now())
    save()
    raise SystemExit(0 if completed else (code or 1))


if __name__ == "__main__":
    main()
