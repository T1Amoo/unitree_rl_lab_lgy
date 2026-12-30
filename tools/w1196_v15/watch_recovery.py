"""Evaluate selected V15 checkpoints as they appear without touching the training process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--every', type=int, help='Assess regular checkpoint intervals starting at this iteration')
    parser.add_argument('--after', type=int, default=0, help='Skip checkpoint labels through this parent iteration')
    parser.add_argument('--also', type=int, nargs='+', default=[], help='Additional checkpoint labels to assess')
    parser.add_argument('--evaluator', type=Path, default=Path(__file__).with_name('evaluate_recovery.py'))
    args = parser.parse_args()
    if args.every is not None and not (0 < args.every <= args.last):
        parser.error('--every must be between 1 and --last')
    if not args.evaluator.is_file():
        parser.error('Missing evaluator ' + str(args.evaluator))
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    targets = sorted({500, 1000, 2000, 2500, 3000, 3300} | set(range(4000, args.last + 1, 1000)))
    targets = [n for n in targets if n <= args.last]
    if args.every is not None:
        targets = list(range(args.every, args.last + 1, args.every))
    targets = sorted(n for n in set(targets + args.also) if args.after < n <= args.last)
    evaluator = args.evaluator.resolve()
    retries = {}
    while True:
        done = [n for n in targets if (output / f'model_{n}.json').is_file()]
        pending = [n for n in targets if n not in done]
        status = dict(run=str(run), completed=done, next_iteration=pending[0] if pending else None)
        for n in pending:
            checkpoint = run / f'model_{n}.pt'
            if not checkpoint.is_file() or time.time() - checkpoint.stat().st_mtime < 20 or retries.get(n, 0) > time.time():
                continue
            print(f'Evaluating {checkpoint}', flush=True)
            with (output / f'model_{n}.log').open('a') as log:
                result = subprocess.run([sys.executable, str(evaluator), '--checkpoint', str(checkpoint),
                                         '--out', str(output / f'model_{n}.json')], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                print(f'Check model_{n}.log for evaluation error {result.returncode}', flush=True)
                retries[n] = time.time() + 300
            else:
                status['completed'].append(n)
                status['completed'].sort()
                status['next_iteration'] = next((i for i in targets if i not in status['completed']), None)
            break
        status['retrying_iterations'] = [n for n in retries if n not in status['completed']]
        path = output / 'status.json'
        body = json.dumps(status, indent=2) + '\n'
        if not path.is_file() or path.read_text() != body:
            tmp = path.with_suffix('.tmp')
            tmp.write_text(body)
            tmp.replace(path)
        if status['next_iteration'] is None:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
