"""Read verified V7 cloud training progress."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[2]
if '--control' not in sys.argv:
    sys.argv.extend(['--control', str(root / 'reports/w1196_v7_20261107/pipeline')])
runpy.run_path(str(root / 'tools/w1196_v6/status.py'), run_name='__main__')
