"""Stop only processes launched by this repository, after verifying fresh identity."""
import json
from pathlib import Path
import signal
import os
import time
import argparse
from terminal_launch import cleanup_tmux

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stack',choices=['walk','pace'],default='walk')
args = parser.parse_args()
directory = Path(__file__).resolve().parent / ('runtime' if args.stack=='walk' else 'pace_runtime')
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
print('Support the robot before stopping; motor power behavior is firmware dependent.')
names = ('Gamepad', 'W1196_policy', 'W1196_motors', 'IMU') if args.stack=='walk' else ('PACE_Gamepad','PACE_collector','PACE_motors','PACE_IMU')
for name in names:
    path = directory / (name + '.json')
    if not path.exists():
        continue
    record = json.loads(path.read_text()); pid = record['pid']
    try:
        ticks = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
        argv = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        continue
    if record['boot_id'] != boot or ticks != record['start_ticks'] or argv != record['argv']:
        print(f'Skip {name}: identity changed'); continue
    os.kill(pid, signal.SIGINT)
    print(f'SIGINT {name}: {pid}')
    time.sleep(.3)

if (directory/'tmux.json').exists():
    for _ in range(25):
        if cleanup_tmux(directory):
            print('Closed this repository\'s tmux session after its nodes exited')
            break
        time.sleep(.2)
