"""Inventory V8 subrecords and measured coverage; preserve group 7 as holdout.

Supply one latest sequence directory for each joint (a resume chain is followed
explicitly). No automatic selection of competing trials, no editing raw data.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from coverage_campaign import ROOT,NAMES,DT,PROFILE,load_plan,fingerprint,completed_records
from dataset import convert,check_dataset_use

REFERENCE=ROOT/'reports/w1196_pace_coverage_20261107/coverage.json'


def stats(clips,joint,reference):
    if not clips:return dict(records=0,coverage_pass=False)
    j=NAMES.index(joint)
    q=np.concatenate([c['dof_pos'][:,j] for c in clips])
    target=np.concatenate([c['des_dof_pos'][:,j] for c in clips])
    velocity=np.concatenate([c['dof_vel'][:,j] for c in clips])
    refs=[v['all_prefall'] for v in reference['walking'].values()]
    required_speed=max(r['speed_abs_p95_p99_max'][1] for r in refs)
    required_q=[min(r['q_p01_p99_rad'][0] for r in refs),max(r['q_p01_p99_rad'][1] for r in refs)]
    required_target=[min(r['target_p01_p99_rad'][0] for r in refs),max(r['target_p01_p99_rad'][1] for r in refs)]
    # Robust ranges avoid allowing one encoder spike to certify coverage.
    actual_q=np.quantile(q,[.001,.999]);actual_target=np.quantile(target,[.001,.999])
    positive_seconds=float(np.count_nonzero(velocity>=required_speed)*DT)
    negative_seconds=float(np.count_nonzero(velocity<=-required_speed)*DT)
    checks=dict(angle=bool(actual_q[0]<=required_q[0] and actual_q[1]>=required_q[1]),
        target=bool(actual_target[0]<=required_target[0] and actual_target[1]>=required_target[1]),
        positive_speed=positive_seconds>=1.,negative_speed=negative_seconds>=1.)
    return dict(records=len(clips),measured_q_p001_p999_rad=actual_q.tolist(),
        target_q_p001_p999_rad=actual_target.tolist(),measured_speed_p95_p99_max=np.quantile(abs(velocity),[.95,.99,1.]).tolist(),
        reference_speed_p99_rad_s=required_speed,reference_q_p01_p99_rad=required_q,
        reference_target_p01_p99_rad=required_target,seconds_above_reference_positive=positive_seconds,
        seconds_above_reference_negative=negative_seconds,
        signed_speed_histogram_edges_rad_s=[-100,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,100],
        signed_speed_histogram_seconds=(np.histogram(velocity,[-100,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,100])[0]*DT).tolist(),
        checks=checks,coverage_pass=all(checks.values()))


def audit(sources,*,synthetic=False,export=None):
    reference=json.loads(REFERENCE.read_text());references={j['joint']:j for j in reference['joints']}
    selected={};errors=[];records=[];joint_stats={}
    for source in sources:
        source=Path(source).resolve()
        try:
            sequence=json.loads((source/'sequence.json').read_text());joint=sequence['joint']
            if joint not in NAMES or joint in selected:raise ValueError('Unknown joint or multiple roots for one joint')
            selected[joint]=completed_records(source,joint,synthetic=synthetic)
        except (OSError,ValueError,KeyError) as e:errors.append(dict(source=str(source),error=str(e)))
    if export is not None:
        if synthetic:raise ValueError('Synthetic data cannot be exported as a real identification dataset')
        export=Path(export);export.mkdir(parents=True,exist_ok=False)
        import torch
    for joint in NAMES:
        available=selected.get(joint,{});plan=load_plan(joint)[1]
        by_role={'fit':[],'validation':[]};group_counts={i:sum(s['group']==i for s in plan) for i in range(1,8)}
        for step in plan:
            if step['name'] not in available:continue
            item=available[step['name']];folder=Path(item['directory'])
            try:
                data=convert(folder,allow_base_motion=True);mode=data['dataset_use']
                check_dataset_use(data,'fit' if mode=='fit' else 'validate')
                by_role[mode].append(data)
                row=dict(joint=joint,name=step['name'],group=step['group'],role=step['role'],dataset_use=mode,
                    raw_directory=str(folder),raw_sha256=data['quality']['raw_sha256'],
                    manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),
                    fixed_base_screen=data['quality']['fixed_base_accepted'],
                    base_gyro_max=data['quality']['max_base_gyro_rad_s'],
                    # Give each fit group equal influence despite differing subrecord counts.
                    proposed_within_joint_weight=1/((6 if mode=='fit' else 1)*group_counts[step['group']]))
                if export is not None:
                    file=Path(joint)/mode/(step['name']+'.pt');(export/file).parent.mkdir(parents=True,exist_ok=True)
                    torch.save(data,export/file);row['file']=str(file)
                    row['file_sha256']=hashlib.sha256((export/file).read_bytes()).hexdigest()
                records.append(row)
            except (OSError,ValueError,KeyError) as e:errors.append(dict(source=str(folder),error=str(e)))
        converted={r['name'] for r in records if r['joint']==joint}
        joint_stats[joint]=dict(missing=[s['name'] for s in plan if s['name'] not in converted],
            fit=stats(by_role['fit'],joint,references[joint]),validation=stats(by_role['validation'],joint,references[joint]))
    complete=not errors and all(not s['missing'] for s in joint_stats.values())
    covered=complete and all(s['fit']['coverage_pass'] and s['validation']['coverage_pass'] for s in joint_stats.values())
    report=dict(format=PROFILE,plan_sha256=fingerprint(),synthetic=synthetic,hardware_io=False,
        source_sequences=[str(Path(s).resolve()) for s in sources],
        coverage_reference=str(REFERENCE.relative_to(ROOT)),reference_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        expected_records=204,accepted_records=len(records),collection_complete=complete,
        recorded_walking_marginal_coverage_pass=covered,ready_for_v8_training=False,
        acceptance_definition='Fit and holdout separately span recorded walking P01-P99 angles and accumulate >=1 s per direction above walking absolute speed P99. Marginal coverage only.',
        pending=['New per-joint fit and independent group-7 model error evaluation',
                 'Angle-speed joint distribution and residuals by speed/direction/workpoint',
                 'Loaded real walking/turning/stopping/slope evaluation; suspension cannot certify contact or torque envelope'],
        errors=errors,joints=joint_stats,records=records)
    if export is not None:(export/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence',type=Path,nargs='*',default=[]);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--export',type=Path);p.add_argument('--synthetic',action='store_true')
    a=p.parse_args();result=audit(a.sequence,synthetic=a.synthetic,export=a.export)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('accepted_records','expected_records','collection_complete','recorded_walking_marginal_coverage_pass','ready_for_v8_training')}))
    if not result['collection_complete'] or not result['recorded_walking_marginal_coverage_pass']:raise SystemExit(2)
