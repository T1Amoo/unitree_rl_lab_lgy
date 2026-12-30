import copy
import json
import unittest
import torch
from retest_data import ROOT, JOINTS, weights, balanced_scores, validate_manifest, hardware_signature, load_records

MANIFEST=ROOT/'data/w1196_pace/retest_dataset_20261106/manifest.json'


class RetestTests(unittest.TestCase):
    def test_subrecord_count_does_not_overweight_group(self):
        entries=[];loss=[]
        for joint in JOINTS:
            for origin in ('previous','highspeed'):
                for group in range(1,7):
                    for _ in range(5 if origin=='highspeed' and group==4 else 1):
                        entries.append(dict(joint=joint,origin=origin,group=group))
                        loss.append([4. if origin=='previous' else 16.,9.])
        result=balanced_scores(torch.tensor(loss),entries)
        torch.testing.assert_close(result,torch.tensor([[10.,9.]]*4))

    def test_group7_cannot_enter_optimization(self):
        m=json.loads(MANIFEST.read_text())
        m['joints']['L4']['fit'].append(copy.deepcopy(m['joints']['L4']['validation'][0]))
        with self.assertRaisesRegex(ValueError,'role leakage'):validate_manifest(m)

    def test_duplicate_raw_data_cannot_cross_roles(self):
        m=json.loads(MANIFEST.read_text())
        m['joints']['R4']['validation'][0]['raw_sha256']=m['joints']['L4']['fit'][0]['raw_sha256']
        with self.assertRaisesRegex(ValueError,'leakage'):validate_manifest(m)

    def test_sim_metadata_is_separate_from_actual_pd(self):
        m=json.loads(MANIFEST.read_text());old=m['source_contracts']['previous'];new=m['source_contracts']['highspeed']
        self.assertNotEqual(old,new);self.assertEqual(hardware_signature(old),hardware_signature(new))
        bad=copy.deepcopy(new);bad['stiffness'][3]+=1
        self.assertNotEqual(hardware_signature(old),hardware_signature(bad))

    def test_real_records_role_and_counts(self):
        counts={}
        for joint in JOINTS:
            counts[joint]=[len(load_records(MANIFEST,joint,role)) for role in ('fit','validation')]
        self.assertEqual(counts,{'L4':[17,4],'L6':[20,3],'R4':[17,4],'R6':[20,3]})


if __name__=='__main__':unittest.main()
