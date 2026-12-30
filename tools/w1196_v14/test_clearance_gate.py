"""Regression checks for the 0.25 m/s clearance criteria and historical gates."""
from copy import deepcopy
import unittest

from supervise_continuation import clearance_gate, compare, transition_diagnostics


GEOMETRIES = ('conservative_rect_gap', 'geom_3d_gap')


def report(speed=.25):
    conditions = {}
    for condition in ('nominal', 'train'):
        results = {}
        for name, sign in [('left', 1), ('right', -1)]:
            trials = [
                dict(seed=seed, prelude=2., extra_delay_steps=[0]*12, encoder_bias_rad=[0.]*12,
                     mean_vy=sign*speed, frames=1600, fell=False, actual_policy_ticks=400,
                     effective_command_all_ticks=True,
                     strict_gaps={k: dict(n_at_or_below_2cm=0, n_above_3cm=1520) for k in GEOMETRIES})
                for seed in range(6)]
            results[name] = dict(trials=trials, total_frames=9600, sole_contact_frames=0,
                                 metrics={k: dict(min=.02001, below={'0.02': 0., '0.04': .05}) for k in GEOMETRIES})
        conditions[condition] = dict(plant_sha256='same', condition=condition, dt_s=.005, policy_dt_s=.02,
                                     speed=speed, duration_s=8., results=results)
    return conditions


def drift_report():
    trials = []
    for condition in ('nominal', 'delay', 'combined'):
        for i in range(6):
            trials.append(dict(condition=condition, scenario=f'test_to_fwd{i}', seed=1,
                               extra_delay_steps=[0]*12, encoder_bias_rad=[0.]*12, command=[.5,0.,0.],
                               prelude_s=2., fell=False, abs_lateral_cm_per_m=10., forward_speed_mps=.5,
                               terminal_yaw_deg=0., abs_terminal_yaw_deg=0., tilt_rms_deg=2.,
                               knee_rom_lr_deg=[28.,28.], clearance_lr_cm=[3.,3.]))
    return dict(trials=trials, protocol='paired', plant_sha256='plant', iteration=10, checkpoint_sha256='weights')


class ClearanceGateTests(unittest.TestCase):
    def setUp(self):
        self.base = report()
        self.current = deepcopy(self.base)
        self.side = self.current['train']['results']['right']
        self.first = self.side['trials'][0]

    def grade(self):
        return clearance_gate(self.base, self.current, strict_gap3=True)

    def test_accepts_exact_95_percent_per_direction_condition(self):
        self.assertTrue(self.grade()['eligible'])

    def test_one_frame_at_or_below_2cm_rejects_even_at_95_percent(self):
        for geom in GEOMETRIES:
            with self.subTest(geom=geom):
                self.first['strict_gaps'][geom]['n_at_or_below_2cm'] = 1
                self.side['metrics'][geom]['min'] = .02
                self.assertFalse(self.grade()['eligible'])
                self.first['strict_gaps'][geom]['n_at_or_below_2cm'] = 0
                self.side['metrics'][geom]['min'] = .02001

    def test_one_frame_exactly_3cm_drops_below_95_percent(self):
        for geom in GEOMETRIES:
            with self.subTest(geom=geom):
                self.first['strict_gaps'][geom]['n_above_3cm'] -= 1
                grade = self.grade()
                self.assertFalse(grade['eligible'])
                self.assertEqual(grade['directions']['train/right'][geom]['worst_seed'], 0)
                self.first['strict_gaps'][geom]['n_above_3cm'] += 1

    def test_speed_approaching_command_from_overshoot_passes(self):
        for trial in self.base['train']['results']['right']['trials']:
            trial['mean_vy'] = -.32
        self.assertTrue(self.grade()['eligible'])

    def test_low_speed_wrong_command_short_trial_contact_fall_reject(self):
        for field, value in [('mean_vy', 0.), ('effective_command_all_ticks', False),
                             ('actual_policy_ticks', 399), ('frames', 1599), ('fell', True)]:
            with self.subTest(field=field):
                original = self.first[field]
                self.first[field] = value
                self.assertFalse(self.grade()['eligible'])
                self.first[field] = original
        self.side['sole_contact_frames'] = 1
        self.assertFalse(self.grade()['eligible'])

    def test_reward_diagnostics_keep_gap_out_of_selection(self):
        for geom in GEOMETRIES:
            self.side['metrics'][geom]['min'] = .008
            self.first['strict_gaps'][geom].update(n_above_3cm=0, n_at_or_below_2cm=600)
        self.assertFalse(self.grade()['eligible'])
        def diagnostics():
            return clearance_gate(self.base, self.current, gap_diagnostics=True)
        result = diagnostics()
        self.assertTrue(result['eligible'])
        self.assertEqual(result['directions']['train/right'][GEOMETRIES[0]]['n_at_or_below_2cm'], 600)
        self.side['sole_contact_frames'] = 1
        self.assertFalse(diagnostics()['eligible'])
        self.side['sole_contact_frames'] = 0
        self.first['mean_vy'] = 0.
        self.assertFalse(diagnostics()['eligible'])

    def test_transition_gaps_only_reported_but_invalid_motion_rejected(self):
        stage = dict(frames=50, expected_frames=50, contacts=0, falls=0, trials=1,
                     projected=dict(min_m=.005, at_or_below_2cm=10, above_3cm_fraction=.6))
        trial = dict(seed=1, prelude_fall=False, segments={'reverse_right': dict(effective_command_matched=True)})
        data = dict(seeds=[1], results={'nominal': {'reverse_right': stage}}, trials={'nominal': [trial]})
        result = transition_diagnostics(data)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['directions']['nominal']['reverse_right']['projected']['min_m'], .005)
        for field, value in [('frames', 40), ('contacts', 1), ('falls', 1)]:
            original = stage[field]
            stage[field] = value
            self.assertFalse(transition_diagnostics(data)['eligible'])
            stage[field] = original
        trial['segments']['reverse_right']['effective_command_matched'] = False
        self.assertFalse(transition_diagnostics(data)['eligible'])

    def test_matched_j6_archive_uses_same_independent_draws_as_current(self):
        try:
            from evaluate_foot_clearance import set_training_stress
        except ModuleNotFoundError as exc:
            if exc.name in ('mujoco', 'torch', 'numpy'):
                self.skipTest('Simulation dependencies required for replay tests')
            raise
        from types import SimpleNamespace
        from math import pi
        import numpy as np
        names = [f'joint_{side}{index}' for side in 'LR' for index in range(1, 7)]
        j6 = [names[5], names[11]]
        j5 = [names[4], names[10]]
        one_deg = [-pi / 180, pi / 180]
        zeros = dict(joints=j6, range_rad=one_deg, distribution='uniform', independent_per_joint=True,
                     resample='episode_reset', observation='q_physical_plus_bias', target='q_encoder_minus_bias')
        sim = SimpleNamespace(dep=dict(joint_names=names, encoder_zero_bias_randomization=zeros,
            command_delay_randomization=dict(groups={n: [n] for n in names}, mode='fitted_plus_extra',
                independent_groups=True, extra_delay_steps=[0, 4], resample='episode_reset', physics_dt=.005)),
            model=SimpleNamespace(opt=SimpleNamespace(timestep=.005)), nominal_steps=np.zeros(12, dtype=int))
        expected = set_training_stress(sim, 431, True)
        self.assertEqual(set(np.flatnonzero(expected['encoder_bias_rad'])), {5, 11})
        zeros.update(joints=j5, range_rad=[-.05, .05], additional_joints=[n for n in names if n not in j5],
                     additional_range_rad=one_deg)
        self.assertEqual(set_training_stress(sim, 431, True), expected)
        self.assertEqual(zeros['joints'], j5)
        with self.assertRaises(ValueError):
            set_training_stress(sim, 431)
        zeros['additional_range_rad'] = [-.1, .1]
        with self.assertRaises(ValueError):
            set_training_stress(sim, 431, True)

    def test_legacy_four_cm_gate_still_applies(self):
        data = report(speed=.15)
        self.assertTrue(clearance_gate(data, data)['eligible'])
        new = deepcopy(data)
        new['train']['results']['right']['metrics']['geom_3d_gap']['below']['0.04'] = .051
        self.assertFalse(clearance_gate(data, new)['eligible'])

    def test_old_material_drift_improvement_only_optional_in_new_mode(self):
        base = drift_report()
        self.assertFalse(compare(base, base)['eligible'])
        grade = compare(base, base, require_drift_gain=False)
        self.assertTrue(grade['eligible'])
        self.assertFalse(grade['material_forward_drift_improvement'])
        worse = deepcopy(base)
        for trial in worse['trials']:
            if trial['condition'] == 'combined':
                trial['abs_lateral_cm_per_m'] += 4.
        self.assertFalse(compare(base, worse, require_drift_gain=False)['eligible'])


if __name__ == '__main__':
    unittest.main()
