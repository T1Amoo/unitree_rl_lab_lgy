"""One-shot supervised cloud launch; preserve old runs and freeze all training sources."""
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
CONTROL = ROOT / "logs/w1196_v3_flatspawn_control_20261105"


def main():
    assert Path(sys.prefix).name == "biped"
    assert sys.version.split()[0] == "3.11.18"
    versions = {name:metadata.version(name) for name in ("isaacsim", "isaaclab", "isaaclab-rl", "torch", "rsl-rl-lib")}
    assert versions == {"isaacsim":"5.1.0.0", "isaaclab":"0.54.2", "isaaclab-rl":"0.4.7", "torch":"2.7.0+cu128", "rsl-rl-lib":"3.1.2"}, versions
    isaac = ROOT.parent / "IsaacLab-v2.3.2"
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=isaac,text=True).strip() == "37ddf626871758333d6ed89cf64ad702aef127d0"
    assert json.loads((ROOT/"reports/w1196_v3_flatspawn_20261105/validation.json").read_text())["status"] == "PASS"
    CONTROL.mkdir(parents=True,exist_ok=True)
    sources = [*ROOT.glob("source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2/**/*.py"),
               *ROOT.glob("source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v3_flatspawn/**/*.py"),
               *ROOT.glob("source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/*.py"),
               *ROOT.glob("tools/w1196_v3_flatspawn/*.py"),
               ROOT/"source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py"]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    command = [sys.executable,"tools/w1196_v3_flatspawn/train.py","--num_envs","4096","--seed","42",
               "--max_iterations","50000","--run_name","v3_flatspawn_scratch_seed42","--headless","--device","cuda:0"]
    state = {"status":"starting", "started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),"argv":command,"cwd":str(ROOT),
             "initialization":"random", "loaded_checkpoint":None,"target_updates":50000,"num_envs":4096,
             "log":str(CONTROL/"train.log"),"packages":versions,"sha256":hashes}
    with (CONTROL/"launch.json").open("x") as f:
        json.dump(state,f,indent=2)
    with tarfile.open(CONTROL/"frozen_source.tar.gz","w:gz") as archive:
        for p in sources:
            archive.add(p,arcname=str(p.relative_to(ROOT)))
    diff = subprocess.run(["git","diff","HEAD"],cwd=ROOT,capture_output=True)
    if diff.returncode == 0:
        (CONTROL/"working_tree.patch").write_bytes(diff.stdout)
    else:
        # Cloud is a synced source snapshot; the local worktree .git path is not portable.
        (CONTROL/"git_snapshot_note.txt").write_text("Cloud checkout has no usable Git worktree metadata; frozen_source.tar.gz and sha256 are the authoritative source snapshot.\n")
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", OMNI_KIT_ACCEPT_EULA="YES", ACCEPT_EULA="Y")
    def save():
        (CONTROL/"status.tmp").write_text(json.dumps(state,indent=2)+"\n")
        (CONTROL/"status.tmp").replace(CONTROL/"status.json")
    with (CONTROL/"train.log").open("x") as log:
        proc = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(status="running",pid=proc.pid,process_start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split(") ",1)[1].split()[19])
        save()
        code = proc.wait()
    state.update(status="completed" if code == 0 else "failed",return_code=code,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
