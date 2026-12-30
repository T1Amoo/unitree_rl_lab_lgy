"""Read-only, fresh boot/PID/argv and training progress report."""
import argparse
import datetime
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
control = ROOT / "logs/w1196_v3_flatspawn_control_20261105"
state = json.loads((control/"status.json").read_text())
proc = Path("/proc") / str(state["pid"])
boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
same_process = False
argv = []
if proc.exists():
    fields = (proc/"stat").read_text().split(") ",1)[1].split()
    argv = (proc/"cmdline").read_bytes().decode().strip("\0").split("\0")
    same_process = boot == state["boot_id"] and fields[19] == state["process_start_ticks"] and argv == state["argv"] and fields[0] != "Z"
log = re.sub(r"\x1b\[[0-9;]*m", "", (control/"train.log").read_text(errors="replace"))
iterations = re.findall(r"Learning iteration\s+(\d+)/(\d+)",log)
run_match = re.search(r"V3 scratch run: (.+)",log)
run = Path(run_match.group(1)) if run_match else None
metrics = {}
for line in log.split("Learning iteration")[-1].splitlines():
    if ":" in line:
        key,value = line.strip().split(":",1)
        try:
            metrics[key] = float(value.strip())
        except ValueError:
            if key in ("Iteration time", "Time elapsed", "ETA"):
                metrics[key] = value.strip()
checkpoints = sorted(run.glob("model_*.pt"),key=lambda p:int(p.stem.split("_")[-1])) if run else []
report = {
    "checked_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "supervisor_status":state["status"],"verified_process_alive":same_process,
    "pid":state["pid"],"boot_id":boot,"process_start_ticks":state["process_start_ticks"],"argv":argv,
    "iteration":int(iterations[-1][0]) if iterations else None,"target_iterations":50000,"num_envs":4096,
    "run":str(run),"latest_checkpoint":str(checkpoints[-1]) if checkpoints else None,
    "metrics":metrics,
}
if run and (run/"scratch_provenance.json").exists():
    report["provenance"] = json.loads((run/"scratch_provenance.json").read_text())
text = json.dumps(report,indent=2)+"\n"
if args.output:
    args.output.write_text(text)
print(text)
