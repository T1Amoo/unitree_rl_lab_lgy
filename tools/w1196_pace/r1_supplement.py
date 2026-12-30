"""Short R1 frequency repeat experiment using the reviewed coverage controller."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import coverage_campaign as coverage
from protocol import ROOT, NAMES, DT

# Same waveform/record schema; the distinct plan hash and metadata identify this supplement.
PROFILE = coverage.PROFILE
JOINT_CHOICES = ['R1']
SUPPORTS_RESUME = False
PLAN_PATH = ROOT / 'tools/w1196_pace/plans/w1196_r1_supplement_20261109.json'
READINESS = ROOT / 'reports/w1196_v8_20261109/r1_supplement_preparation/readiness.json'
contract = coverage.contract
check_window = coverage.check_window


def build_plan():
    waves = {2.: 3.5/(2*np.pi*2.), 2.3: 3.36/(2*np.pi*2.3),
             3.: .72*3.5/(2*np.pi*3.), 4.: .72*3.5/(2*np.pi*4.)}
    steps = []
    for i, frequency in enumerate([2., 2.3, 3., 4., 4., 3., 2.3, 2.]):
        held = frequency == 2.3
        repeat = i >= 4
        wave = coverage.Wave(joint='R1', amplitude=waves[frequency], f0=frequency, f1=frequency,
                             duration=16., before=2., after=2., taper=3.)
        group = 7 if held else 6 if repeat else {2.: 1, 3.: 2, 4.: 3}[frequency]
        name = f'{i+1:02d}_{frequency:g}Hz_' + ('independent_validation' if held else 'repeat' if repeat else 'fit')
        steps.append(dict(name=name, family='1', group=group,
                          role='holdout' if held else 'repeatability' if repeat else 'fit',
                          center_rad=-.175, wave=asdict(wave), requires_completed=[],
                          frequency_hz=frequency, pair_id=f'{frequency:g}Hz'))
    return dict(format='w1196_r1_frequency_supplement_v1', record_profile=PROFILE,
                joint_order=['R1'], fixture='table_operator_fixed_same_support_throughout',
                support_degrees={'left_tests': -90, 'right_tests': 90},
                subrecords=steps, original_group7_used=False, independent_validation_hz=2.3,
                selection_rule='Both 2.3 Hz clips are validation only; no fitting or parameter selection.',
                recording='q_des, q, dq, effort, IMU orientation/angular velocity, motor temperatures/health',
                nominal_seconds=8*31+12, return_seconds=4., physical_pd_changed=False)


def fingerprint():
    return hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()


def load_plan(joint, *, fast_mock=False):
    if joint != 'R1' or fast_mock:
        raise ValueError('This fixed plan is only for R1')
    plan = json.loads(PLAN_PATH.read_text())
    assert plan == json.loads(json.dumps(build_plan()))
    steps = [{**s, 'wave': coverage.Wave(**s['wave'])} for s in plan['subrecords']]
    check_window(steps, -.9, .55)
    return plan, steps


class Controller(coverage.Controller):
    def __init__(self, joint, cfg, lower, upper, *, fast_mock=False):
        super().__init__(joint, cfg, lower, upper, fast_mock=fast_mock)
        self.plan, self.steps = load_plan(joint, fast_mock=fast_mock)
        check_window(self.steps, lower, upper)
        self.startup_description = 'R1 补录 8 段；L2 +90°；2/2.3/3/4 Hz 正序后反序重复，保持同一固定方式。'

    def record_metadata(self):
        return {**super().record_metadata(), 'supplement': dict(
            format=self.plan['format'], pair_id=self.step['pair_id'],
            independent_validation_hz=2.3, role_frozen_before_collection=True,
            fixture=self.plan['fixture'], original_group7_used=False)}


def verify_readiness():
    state = json.loads(READINESS.read_text())
    if not state['offline_prepared'] or state['plan_sha256'] != fingerprint():
        raise ValueError('R1 supplement preparation missing or changed')
    for path, sha in state['source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != sha:
            raise ValueError('Prepared source changed: '+path)
    return state


if __name__ == '__main__':
    PLAN_PATH.write_text(json.dumps(build_plan(), indent=2)+'\n')
