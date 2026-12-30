"""Launch the frozen V3 scratch experiment once, supervised inside tmux."""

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
CONTROL = ROOT / "logs/w1196_v3_control"
MANIFEST = ROOT / "reports/w1196_v3/manifest.json"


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
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    handoff = json.loads((ROOT / "logs/w1196_v2_stop_control/handoff_v3.json").read_text())
    assert handoff["status"] == "stopped_for_v3_scratch" and handoff["boot_id"] == boot
    old_proc = Path(f"/proc/{handoff['source_pid']}")
    if old_proc.exists():
        fields = (old_proc / "stat").read_text().split(") ", 1)[1].split()
        assert fields[0] == "Z" or fields[19] != str(handoff["source_start_ticks"]), "V2 still running"
    assert hashlib.sha256(Path(handoff["checkpoint"]).read_bytes()).hexdigest() == handoff["checkpoint_sha256"]
    CONTROL.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "tools/w1196_v3/train.py", "--num_envs", "4096", "--seed", "42",
               "--max_iterations", "50000", "--run_name", "v3_scratch_seed42", "--headless", "--device", "cuda:0"]
    state = {"status": "starting", "started_utc": now(), "cwd": str(ROOT), "argv": command,
             "boot_id": boot, "initialization": "random", "loaded_checkpoint": None,
             "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
             "log": str(CONTROL / "train.log"), "experiment_name": manifest["experiment_name"],
             "target_updates": 50000, "num_envs": 4096, "seed": 42,
             "previous_v2_checkpoint_preserved": handoff["checkpoint"]}
    with (CONTROL / "launch.json").open("x") as stream:
        json.dump(state, stream, indent=2)
    with tarfile.open(CONTROL / "frozen_source.tar.gz", "w:gz") as archive:
        for relative in manifest["sha256"]:
            archive.add(ROOT / relative, arcname=relative, recursive=False)
        archive.add(MANIFEST, arcname=str(MANIFEST.relative_to(ROOT)), recursive=False)
    (CONTROL / "working_tree.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    (CONTROL / "package_versions.json").write_text(json.dumps(
        {d.metadata["Name"]: d.version for d in metadata.distributions()}, indent=2, sort_keys=True) + "\n")

    def save():
        temp = CONTROL / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(CONTROL / "status.json")

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with (CONTROL / "train.log").open("x") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        state.update(status="running", pid=proc.pid,
                     process_start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split(") ", 1)[1].split()[19])
        save()
        code = proc.wait()
    completed = code == 0 and "[COMPLETED] V3 updates 50000" in (CONTROL / "train.log").read_text(errors="replace")
    state.update(status="completed" if completed else "failed", return_code=code, ended_utc=now())
    save()
    raise SystemExit(0 if completed else (code or 1))


if __name__ == "__main__":
    main()
