"""Preserve the reviewed per-joint data selection while fitting all twelve joints."""
import argparse
import json
from pathlib import Path

from protocol import ROOT, NAMES
from retest_data import digest, write, hardware_signature
from subset_fit_data import load_records as load_subset
from coverage_refresh_data import load_records as load_refresh

FORMAT = 'w1196_pace_composed_v1'
SUBSET = 'data/w1196_pace/coverage_subset_dataset_20261107/manifest.json'
REFRESH = 'data/w1196_pace/coverage_refresh_dataset_20261109/manifest.json'
REFRESH_JOINTS = {'L5', 'L6', 'R1', 'R2', 'R3', 'R4', 'R5'}


def source_path(entry):
    p = (ROOT / entry['manifest']).resolve()
    if not p.is_relative_to(ROOT.resolve()) or digest(p) != entry['sha256']:
        raise ValueError('Dataset source changed or escaped repository')
    return p


def validate_manifest(m):
    if m['format'] != FORMAT or m['joint_order'] != NAMES or set(m['sources']) != set(NAMES):
        raise ValueError('All twelve joints required')
    if m['validation_group'] != 7 or m['holdout_used_for_parameter_selection']:
        raise ValueError('Invalid validation split')
    seen = set()
    for joint in NAMES:
        p = source_path(m['sources'][joint])
        s = json.loads(p.read_text())
        expected = REFRESH if joint in REFRESH_JOINTS else SUBSET
        if m['sources'][joint]['manifest'] != expected:
            raise ValueError('Changed calibration epoch or acquisition selection')
        if hardware_signature(m['contract']) != hardware_signature(s['contract']):
            raise ValueError('Robot contract mismatch')
        for role in ('fit','validation'):
            es=s['joints'][joint][role]
            if {e['group'] for e in es} != (set(range(1,7)) if role=='fit' else {7}):
                raise ValueError('Missing groups or holdout leakage')
            for e in es:
                if e['raw_sha256'] in seen:raise ValueError('Duplicate recording across composed dataset')
                seen.add(e['raw_sha256'])


def load_records(path,joint,role):
    m=json.loads(Path(path).read_text());validate_manifest(m)
    p=source_path(m['sources'][joint])
    loader=load_refresh if joint in REFRESH_JOINTS else load_subset
    return [({**e,'source_manifest':str(p.relative_to(ROOT))},d) for e,d in loader(p,joint,role)]


def build(output):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    source={name:json.loads((ROOT/name).read_text()) for name in (SUBSET,REFRESH)}
    m=dict(format=FORMAT,joint_order=NAMES,contract=source[REFRESH]['contract'],
        validation_group=7,holdout_used_for_parameter_selection=False,
        weighting='Preserve each joint source weighting: L1-L4/R6 previous and coverage equally; L5/L6/R1-R5 latest coverage only. Equal groups then subrecords, duration-normalized MSE.',
        raw_data_edited=False,paired_suspended_data_included=False,sources={},record_counts={})
    for joint in NAMES:
        relative=REFRESH if joint in REFRESH_JOINTS else SUBSET
        m['sources'][joint]=dict(manifest=relative,sha256=digest(ROOT/relative))
        m['record_counts'][joint]={role:len(source[relative]['joints'][joint][role]) for role in ('fit','validation')}
    validate_manifest(m)
    assert sum(x['fit'] for x in m['record_counts'].values())==223
    assert sum(x['validation'] for x in m['record_counts'].values())==46
    write(output/'manifest.json',m)
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(build(args.output),indent=2))
