"""Offline regression checks for fitting/validation separation and batch scoring."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from fit_batch_data import load_recordings, pack_recordings, equal_recording_mse
from protocol import ROOT, NAMES, contract

MANIFEST = ROOT/'data/w1196_pace/fit_dataset_20261105/manifest.json'


class BatchDataTests(unittest.TestCase):
    def test_all_84_real_recordings_have_disjoint_roles_and_support_mapping(self):
        for joint in NAMES:
            for role, count in [('fit', 6), ('validation', 1)]:
                records = load_recordings(MANIFEST, joint, role, contract())
                self.assertEqual(len(records), count)
                packed = pack_recordings(records, 'cpu')
                for i, (_, data) in enumerate(records):
                    active = NAMES.index(joint)
                    torch.testing.assert_close(packed['target'][i, :len(data['time']), active], data['des_dof_pos'][:, active])
                    if data.get('support_pose_override'):
                        support = NAMES.index(data['support_pose_override']['joint'])
                        self.assertNotEqual(active, support)
                        self.assertEqual(float(packed['target'][i, :, support].abs().max()), 0.)
                        self.assertEqual(float(packed['initial'][i, support]), 0.)

    def test_equal_clip_weight_and_padding_exclusion(self):
        measured = torch.zeros(2, 4, 12)
        trajectory = torch.zeros(2, 2, 4, 12)
        trajectory[0, 0, :2, 0] = 1.
        trajectory[1, 0, :, 0] = 3.
        trajectory[:, 1, :, 0] = 2.
        trajectory[0, :, 2:, 0] = 1e6  # padding cannot affect scores
        score, per_clip = equal_recording_mse(trajectory, measured, [2, 4], 0)
        torch.testing.assert_close(score, torch.tensor([5., 4.]))
        self.assertEqual(int(score.argmin()), 1)

    def test_holdout_cannot_be_relabelled_as_fit(self):
        m = json.loads(MANIFEST.read_text())
        m['joints']['L1']['fit'][-1] = copy.deepcopy(m['joints']['L1']['validation'][0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'manifest.json'; path.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'six fitting groups'):
                load_recordings(path, 'L1', 'fit', contract())

    def test_duplicate_raw_record_rejected_across_roles(self):
        m = json.loads(MANIFEST.read_text())
        m['joints']['L1']['validation'][0]['raw_sha256'] = m['joints']['L1']['fit'][0]['raw_sha256']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'manifest.json'; path.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'leakage'):
                load_recordings(path, 'L1', 'fit', contract())


if __name__ == '__main__':
    unittest.main()
