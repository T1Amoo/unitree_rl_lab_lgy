"""Preserve old R1 groups and the new predesignated frequency repeat split."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/w1196_pace'))
from protocol import NAMES, DT
from dataset import convert, check_dataset_use
from coverage_refresh_data import load_records as load_old
from retest_data import digest, write, hardware_signature
from r1_supplement import load_plan, fingerprint

FORMAT = 'w1196_r1_supplement_fit_v1'


def build(raw, output, viscous_upper, warm=None):
    raw, output = Path(raw), Path(output)
    assert viscous_upper in (3., 6.)
    seq = json.loads((raw/'sequence.json').read_text())
    assert seq['status']=='complete' and len(seq['groups'])==8 and not seq['synthetic']
    assert seq['plan_sha256']==fingerprint()
    output.mkdir(parents=True, exist_ok=False)
    old_manifest=ROOT/'data/w1196_pace/coverage_refresh_dataset_20261109/manifest.json'
    m=json.loads(old_manifest.read_text())
    result=dict(format=FORMAT,joint_order=['R1'],contract=m['contract'],
                old_manifest=str(old_manifest.relative_to(ROOT)),old_manifest_sha256=digest(old_manifest),
                source_raw=str(raw.relative_to(ROOT)),source_plan_sha256=fingerprint(),
                viscous_upper=viscous_upper,holdout_used_for_parameter_selection=False,
                weighting='Five frequency families equally weighted. Within 2 Hz, final two repeats receive 70 percent; all earlier 2 Hz share 30 percent. Within final repeats, lower-motion full-cycle windows have 4x sample weight. New 2.3 Hz remains validation only.',
                supplement={'fit':[],'validation':[]})
    quality=[]
    for step, actual in zip(load_plan('R1')[1], seq['groups']):
        assert actual['directory']==step['name'] and actual['status']=='complete'
        folder=raw/step['name'];data=convert(folder,allow_base_motion=True)
        assert data['active_joint']=='R1' and data['source']=='real_robot'
        assert hardware_signature(data['contract'])==hardware_signature(m['contract'])
        role='validation' if step['role']=='holdout' else 'fit'
        check_dataset_use(data,'validate' if role=='validation' else 'fit')
        assert (step['wave'].f0==2.3)==(role=='validation')
        for key,value in list(data.items()):
            if isinstance(value,np.ndarray):
                data[key]=torch.as_tensor(value,dtype=torch.float64 if key=='time' else torch.float32)
        path=Path(role)/(step['name']+'.pt');(output/path).parent.mkdir(exist_ok=True)
        torch.save(data,output/path)
        entry=dict(joint='R1',origin='supplement',name=step['name'],group=step['group'],role=step['role'],
                   file=str(path),sha256=digest(output/path),raw_sha256=data['quality']['raw_sha256'],
                   wave=actual['spec']['wave'],samples=len(data['time']),quality=data['quality'])
        result['supplement'][role].append(entry)
        quality.append(dict(name=step['name'],role=role,**data['quality']))
    assert len(result['supplement']['fit'])==6 and len(result['supplement']['validation'])==2
    result['incomplete_records_excluded']=[]
    if warm is not None:
        warm=Path(warm);ws=json.loads((warm/'sequence.json').read_text())
        result['warm_raw']=str(warm.relative_to(ROOT))
        for item in ws['groups']:
            if item['status']=='complete':
                data=convert(warm/item['directory'],allow_base_motion=True)
            elif item['status']=='aborted' and ws.get('reason')=='stale health':
                from recording_prefix import convert_prefix
                data=convert_prefix(warm/item['directory'],16.5,allow_base_motion=True)
                result['incomplete_records_excluded'].append(dict(name=item['directory'],reason=ws.get('reason'),
                    retained_prefix_seconds=16.5,excluded='Only samples after 16.5 seconds; RAW remains aborted'))
            else:
                result['incomplete_records_excluded'].append(dict(name=item['directory'],reason=ws.get('reason')))
                continue
            check_dataset_use(data,'fit')
            assert data['active_joint']=='R1' and data['source']=='real_robot'
            assert hardware_signature(data['contract'])==hardware_signature(m['contract'])
            t=np.asarray(data['time']);gyro=np.linalg.norm(data['imu_omega'],axis=1)
            blocks=[]
            for start in range(5,15):
                mask=(t>=start)&(t<start+1.)
                if mask.sum()>=198:blocks.append((start,float(np.sqrt(np.mean(gyro[mask]**2)))))
            assert len(blocks)==10
            threshold=float(np.quantile([v for _,v in blocks],.3))
            weights=np.ones(len(t),dtype=np.float32)
            for start,rms in blocks:
                if rms<=threshold:weights[(t>=start)&(t<start+1.)]=4.
            data['fit_sample_weights']=weights
            data['low_motion_weighting']=dict(method='Lowest 30 percent of ten one-second steady blocks in this recording',
                full_cycles_per_block=2,threshold_gyro_rms_rad_s=threshold,low_motion_weight=4.,other_weight=1.,
                blocks=[dict(start_s=s,gyro_rms_rad_s=v,upweighted=v<=threshold) for s,v in blocks],
                relative_motion_selection_not_a_fixed_base_acceptance=True,model_errors_used=False)
            for key,value in list(data.items()):
                if isinstance(value,np.ndarray):data[key]=torch.as_tensor(value,dtype=torch.float64 if key=='time' else torch.float32)
            path=Path('fit')/(item['directory']+'.pt');torch.save(data,output/path)
            entry=dict(joint='R1',origin='supplement',name=item['directory'],group=item['group'],role=item['role'],
                file=str(path),sha256=digest(output/path),raw_sha256=data['quality']['raw_sha256'],
                wave=item['spec']['wave'],samples=len(data['time']),quality=data['quality'],priority_final_2hz=True,
                low_motion_weighting=data['low_motion_weighting'],raw_prefix_recovery=data.get('raw_prefix_recovery'))
            result['supplement']['fit'].append(entry)
            quality.append(dict(name=item['directory'],role='fit',**data['quality']))
    result['fit_records']=14+len(result['supplement']['fit'])
    write(output/'manifest.json',result);write(output/'quality.json',quality)
    return result


def load_records(path,joint,role):
    path=Path(path);m=json.loads(path.read_text())
    assert m['format']==FORMAT and joint=='R1' and role in ('fit','validation')
    assert not m['holdout_used_for_parameter_selection']
    old=ROOT/m['old_manifest'];assert digest(old)==m['old_manifest_sha256']
    records=load_old(old,joint,role)
    for entry in m['supplement'][role]:
        p=(path.parent/entry['file']).resolve();assert p.is_relative_to(path.parent.resolve())
        assert digest(p)==entry['sha256']
        data=torch.load(p,map_location='cpu',weights_only=True)
        check_dataset_use(data,'validate' if role=='validation' else 'fit')
        assert data['active_joint']==joint and data['dataset_use']==role
        assert (entry['wave']['f0']==2.3)==(role=='validation')
        records.append((entry,data))
    assert len(records)==(m['fit_records'] if role=='fit' else 5)
    assert len({e['raw_sha256'] for e,d in records})==len(records)
    return records


def balanced_scores(per_clip,entries,*,joint_order):
    assert joint_order==['R1'] and all(e['joint']=='R1' for e in entries)
    if any(e.get('priority_final_2hz') for e in entries):
        def family(e):
            w=e['wave'];f=w['f0']
            if w['f0']!=w['f1'] or f<1:return 'low'
            if f in (2.,3.,4.):return str(f)
            return 'other'
        families={family(e) for e in entries};assert len(families)==5
        weights=[]
        for e in entries:
            peers=[x for x in entries if family(x)==family(e)]
            if family(e)=='2.0':
                priority=bool(e.get('priority_final_2hz'))
                own=[x for x in peers if bool(x.get('priority_final_2hz'))==priority]
                weights.append((.7 if priority else .3)/len(own)/len(families))
            else:weights.append(1/len(peers)/len(families))
        w=torch.tensor(weights,device=per_clip.device,dtype=per_clip.dtype)
        assert abs(sum(weights)-1)<1e-8
        return (per_clip*w[:,None]).sum(0,keepdim=True)
    weights=[]
    origins={e['origin'] for e in entries}
    for e in entries:
        own=[x for x in entries if x['origin']==e['origin']]
        key=(lambda x:x['wave']['f0']) if e['origin']=='supplement' else (lambda x:x['group'])
        groups={key(x) for x in own};count=sum(key(x)==key(e) for x in own)
        weights.append(1/(len(origins)*len(groups)*count))
    w=torch.tensor(weights,device=per_clip.device,dtype=per_clip.dtype)
    assert abs(sum(weights)-1)<1e-8
    return (per_clip*w[:,None]).sum(0,keepdim=True)
