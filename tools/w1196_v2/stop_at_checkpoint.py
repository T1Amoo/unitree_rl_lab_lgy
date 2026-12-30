"""Stop the identified V2 process only after a complete requested checkpoint exists."""

import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.control / "status.json").read_text())
    pid = source["pid"]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert boot == source["boot_id"]
    expected = source["argv"]

    def identity():
        proc = Path(f"/proc/{pid}")
        try:
            fields = (proc / "stat").read_text().split(") ", 1)[1].split()
            argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
            return fields[0] != "Z" and fields[19] == str(source["process_start_ticks"]) and argv == expected
        except (FileNotFoundError, ProcessLookupError):
            return False

    record = {"status": "waiting", "source_pid": pid, "boot_id": boot,
              "checkpoint": str(args.checkpoint), "requested_iteration": args.iteration,
              "purpose": "user-authorized V2 stop-objective fine-tuning"}
    target = args.control / "handoff_9000.json"

    def save():
        record["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        tmp.replace(target)

    save()
    while not args.checkpoint.exists():
        if not identity():
            raise RuntimeError("Original training identity changed before checkpoint was saved")
        time.sleep(1)
    # Loading the entire archive rejects a checkpoint still being written.
    for attempt in range(60):
        try:
            blob = args.checkpoint.read_bytes()
            payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
            assert int(payload["iter"]) == args.iteration
            assert payload["optimizer_state_dict"]["state"]
            assert all(torch.isfinite(v).all() for v in payload["model_state_dict"].values())
            break
        except (EOFError, RuntimeError, OSError):
            if attempt == 59:
                raise
            time.sleep(1)
    record.update(status="checkpoint_verified", checkpoint_sha256=hashlib.sha256(blob).hexdigest(),
                  checkpoint_size=len(blob))
    save()
    if not identity():
        raise RuntimeError("Refusing signal: original training identity changed")
    os.kill(pid, signal.SIGINT)
    for _ in range(60):
        if not identity():
            record["status"] = "stopped_for_v2_finetune"
            save()
            print(json.dumps(record), flush=True)
            return
        time.sleep(1)
    record["status"] = "interrupt_sent_process_still_running"
    save()
    raise RuntimeError("SIGINT did not stop the original process; inspect before continuing")


if __name__ == "__main__":
    main()
