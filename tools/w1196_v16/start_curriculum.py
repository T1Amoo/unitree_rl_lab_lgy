"""Advance first-step shaping only after reproducible forward onsets in MuJoCo."""
import json
from pathlib import Path


def passes_forward(rows, target_cm, load_transfer=False):
    def has_landing(row):
        if load_transfer:
            return any(0 < time_s <= 2.5 for time_s, _, _ in row.get("load_transfer_landings_first_2p5s", ()))
        landing = row.get("first_valid_landing_s")
        return landing is not None and landing <= 2.5

    if len(rows) != 3 or len({r['seed'] for r in rows}) != 3 or any(r['fell'] for r in rows):
        return False
    return sum(
        r.get('com_travel_before_first_lift_cm') is not None
        and r['com_travel_before_first_lift_cm'] <= target_cm
        and has_landing(r)
        for r in rows
    ) >= 2


class StartCurriculum:
    def __init__(self, run, evaluations, parent_iteration, initial_cm, load_transfer=False):
        self.run = Path(run).resolve()
        self.evaluations = Path(evaluations)
        self.load_transfer = load_transfer
        self.limit_cm = initial_cm
        self.stage_start = parent_iteration
        self.last_seen = parent_iteration
        self.streak = 0

    def update(self, iteration):
        if self.limit_cm <= 9:
            return
        files = sorted((int(p.stem[6:]), p) for p in self.evaluations.glob('model_*.json'))
        for n, path in files:
            if not self.last_seen < n <= iteration:
                continue
            result = json.loads(path.read_text())
            expected = self.run / f'model_{n}.pt'
            if Path(result['checkpoint']).resolve() != expected:
                continue
            passed = passes_forward(result['cases']['forward'], self.limit_cm - 1, self.load_transfer)
            self.last_seen = n
            self.streak = self.streak + 1 if passed else 0
            if self.streak >= 2:
                self.limit_cm -= 1
                self.stage_start = self.last_seen = iteration
                self.streak = 0
                break
        state = dict(zero_cm=self.limit_cm, stage_start=self.stage_start, last_evaluated=self.last_seen,
                     consecutive_passes=self.streak, floor_cm=9)
        path = self.run / 'prelift_curriculum.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(path)
