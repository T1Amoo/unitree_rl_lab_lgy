"""Record this launch's process identity, then replace it with the ROS node."""
import json
import os
from pathlib import Path
import sys

runtime_name = os.environ.get('W1196_RUNTIME_NAME','runtime')
if runtime_name not in ('runtime','pace_runtime'):
    raise ValueError('Unknown runtime directory')
directory = Path(__file__).resolve().parent / runtime_name
directory.mkdir(exist_ok=True)
label, command = sys.argv[1], sys.argv[2:]
pid = os.getpid()
record = {'pid': pid, 'start_ticks': Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19],
          'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'argv': command}
path = directory / (label.replace(' ', '_') + '.json')
temporary = path.with_suffix('.tmp'); temporary.write_text(json.dumps(record, indent=2)); temporary.replace(path)
os.execv(command[0], command)
