"""V7 entry point: aligned friction/group delays, mirror off, fresh initialization."""
from pathlib import Path
import runpy
import sys

if any(arg == '--experiment-version' or arg.startswith('--experiment-version=') for arg in sys.argv[1:]):
    raise SystemExit('Use the V6 entry point for other experiment versions')
if not any(arg == '--max_iterations' or arg.startswith('--max_iterations=') for arg in sys.argv[1:]):
    sys.argv.extend(['--max_iterations', '100000'])
sys.argv.extend(['--experiment-version', 'v7'])
shared = Path(__file__).resolve().parents[1] / 'w1196_v6'
sys.path.insert(0, str(shared))
runpy.run_path(str(shared / 'train.py'), run_name='__main__')
