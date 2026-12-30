import copy
import json
import os
from pathlib import Path
import pytest
import torch
from subset_fit_data import JOINTS,ROOT,PREVIOUS_COUNTS,validate_manifest,weights,balanced_scores,load_records

MANIFEST=Path(os.environ.get('W1196_SUBSET_MANIFEST',ROOT/'data/w1196_pace/coverage_subset_dataset_20261107/manifest.json'))


def test_equal_origin_and_group_influence_despite_different_record_counts():
    es=[dict(joint=j,origin=o,group=g) for j in JOINTS for o in ['previous','coverage']
        for g in range(1,7) for k in range(3 if o=='coverage' and g==4 else 1)]
    loss=torch.tensor([[4. if e['origin']=='coverage' and e['group']==4 else 1.] for e in es])
    result=balanced_scores(loss,es)
    torch.testing.assert_close(result,torch.full((len(JOINTS),1),1.25))


@pytest.mark.skipif(not MANIFEST.exists(),reason='Dataset is not built yet')
def test_real_snapshot_has_seven_complete_joints_and_strict_holdout():
    m=json.loads(MANIFEST.read_text());validate_manifest(m)
    for j in m['joint_order']:
        assert len(load_records(MANIFEST,j,'fit'))==14+PREVIOUS_COUNTS[j][0]
        assert len(load_records(MANIFEST,j,'validation'))==3+PREVIOUS_COUNTS[j][1]
    bad=copy.deepcopy(m);bad['joints']['L1']['fit'][-1]=copy.deepcopy(bad['joints']['L1']['validation'][0])
    with pytest.raises(ValueError):validate_manifest(bad)
    bad=copy.deepcopy(m);bad['joints']['L2']['fit'][0]['raw_sha256']=bad['joints']['L1']['fit'][0]['raw_sha256']
    with pytest.raises(ValueError,match='Duplicate'):validate_manifest(bad)
