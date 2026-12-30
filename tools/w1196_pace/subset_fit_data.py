"""Frozen seven-joint coverage dataset; old/new group-balanced fitting, group 7 held out."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from coverage_campaign import ROOT,NAMES,DT,PROFILE,fingerprint,load_plan,contract
from dataset import convert,check_dataset_use
from replay_support import replay_inputs
from retest_data import digest,write,weights,hardware_signature

JOINTS=['L1','L2','L3','L4','L5','L6','R6']
FORMAT='w1196_pace_coverage_subset_v1'
ORIGINS=('previous','coverage')
PREVIOUS_COUNTS={j:((17,4) if j=='L4' else (20,3) if j in ('L6','R6') else (6,1)) for j in JOINTS}


def validate_manifest(m):
    order=m['joint_order']
    if m['format']!=FORMAT or not order or order!=[j for j in JOINTS if j in order]:raise ValueError('Wrong subset format/joint order')
    if set(m['joints'])!=set(order):raise ValueError('Joint scope mismatch')
    entries=[]
    for joint in order:
        for role in ('fit','validation'):
            es=m['joints'][joint][role]
            for origin in ORIGINS:
                selected=[e for e in es if e['origin']==origin]
                expected=set(range(1,7)) if role=='fit' else {7}
                if {e['group'] for e in selected}!=expected:raise ValueError('Group/role leakage or missing group')
                wanted=PREVIOUS_COUNTS[joint][0 if role=='fit' else 1] if origin=='previous' else (14 if role=='fit' else 3)
                if len(selected)!=wanted:raise ValueError('Unexpected subrecord count')
                if any(e['joint']!=joint for e in selected):raise ValueError('Joint mismatch')
            if abs(float(weights(es).sum())-1)>1e-12:raise ValueError('Bad weights')
            entries.extend(es)
    for field in ('sha256','raw_sha256','file'):
        values=[e[field] for e in entries]
        if len(values)!=len(set(values)):raise ValueError('Duplicate recording/leakage: '+field)


def load_records(path,joint,role):
    path=Path(path);m=json.loads(path.read_text());validate_manifest(m);records=[]
    for e in m['joints'][joint][role]:
        p=(path.parent/e['file']).resolve()
        if not p.is_relative_to(path.parent.resolve()) or digest(p)!=e['sha256']:raise ValueError('Changed/outside recording')
        d=torch.load(p,map_location='cpu',weights_only=True)
        if (d['contract']!=m['source_contracts'][e.get('contract_origin',e['origin'])] or
            hardware_signature(d['contract'])!=hardware_signature(m['contract']) or
            d['joint_names']!=NAMES or d['active_joint']!=joint):raise ValueError('Contract/joint mismatch')
        if d['source']!='real_robot' or d['dataset_use']!=role:raise ValueError('Source/role mismatch')
        check_dataset_use(d,'fit' if role=='fit' else 'validate')
        if d['quality']['raw_sha256']!=e['raw_sha256']:raise ValueError('Raw provenance mismatch')
        n=len(d['time'])
        for key in ('dof_pos','dof_vel','des_dof_pos'):
            if d[key].shape!=(n,12) or not torch.isfinite(d[key]).all():raise ValueError('Invalid tensor')
        if n<2 or not torch.allclose(torch.diff(d['time']).double(),torch.full((n-1,),DT,dtype=torch.float64),atol=1e-7,rtol=0):raise ValueError('Invalid timebase')
        q=torch.tensor(d['base_quaternion'])
        if q.shape!=(4,) or not torch.isfinite(q).all() or abs(float(q.norm())-1)>1e-4:raise ValueError('Invalid orientation')
        replay_inputs(d);records.append((e,d))
    return records


def balanced_scores(per_clip,entries,device=None,joint_order=None):
    result=[]
    for joint in JOINTS if joint_order is None else joint_order:
        ids=[i for i,e in enumerate(entries) if e['joint']==joint]
        if not ids:raise ValueError('Missing joint in scoring batch')
        w=weights([entries[i] for i in ids]).to(device=per_clip.device,dtype=per_clip.dtype)
        result.append((per_clip[ids]*w[:,None]).sum(0))
    return torch.stack(result)


def selected_records(raw_root,inventory,joint):
    """Use explicit inventoried paths, not edited remote absolute resume references."""
    expected={s['name']:s for s in load_plan(joint)[1]};selected=inventory['selected'][joint]
    seq=json.loads((raw_root/selected['root']/'sequence.json').read_text())
    if seq['status']!='complete' or seq['joint']!=joint or seq['plan_sha256']!=fingerprint():raise ValueError('Incomplete/wrong source sequence')
    if set(selected['records'])!=set(expected):raise ValueError('Incomplete selected joint')
    for name,record in selected['records'].items():
        folder=(raw_root/record['directory']).resolve();step=expected[name]
        if not folder.is_relative_to(raw_root.resolve()):raise ValueError('Outside raw root')
        m=json.loads((folder/'manifest.json').read_text())
        if m['status']!='complete' or m.get('synthetic') or m['profile']!=PROFILE:raise ValueError('Not complete real coverage data')
        if m['plan_sha256']!=fingerprint() or m['chirp']!=json.loads(json.dumps(asdict(step['wave']))):raise ValueError('Frozen trajectory mismatch')
        if m['sequence']['group']!=step['group'] or m['sequence']['role']!=step['role']:raise ValueError('Role mismatch')
        if not np.isclose(m['center'][NAMES.index(joint)],step['center_rad'],atol=1e-9,rtol=0):raise ValueError('Workpoint mismatch')
        yield name,step,folder,m


def build(inventory_path,raw_root,previous_path,out,joints=None):
    inventory_path=Path(inventory_path);raw_root=Path(raw_root);previous_path=Path(previous_path);out=Path(out)
    inv=json.loads(inventory_path.read_text());assert set(inv['selected'])==set(JOINTS)
    joints=JOINTS if joints is None else joints
    assert joints and joints==[j for j in JOINTS if j in joints]
    # Preserve all original source JSON; local relocation is only in this new index.
    for rel,sha in inv['files_sha256'].items():
        if rel.split('/')[0] not in joints:continue
        p=(raw_root/rel).resolve()
        if not p.is_relative_to(raw_root.resolve()) or digest(p)!=sha:raise ValueError('Local/robot snapshot mismatch: '+rel)
    old=json.loads(previous_path.read_text());current=contract()
    retest_path=ROOT/'data/w1196_pace/retest_dataset_20261106/manifest.json';retest=json.loads(retest_path.read_text())
    if hardware_signature(old['contract'])!=hardware_signature(current):raise ValueError('Changed hardware contract')
    out.mkdir(parents=True,exist_ok=False)
    m=dict(format=FORMAT,joint_order=joints,contract=current,source_contracts={'previous':old['contract'],
        'previous_highspeed':retest['source_contracts']['highspeed'],'coverage':current},
        source_manifest_sha256={'previous':digest(previous_path),'previous_highspeed':digest(retest_path)},inventory_sha256=digest(inventory_path),plan_sha256=fingerprint(),
        weighting='Equal previous/coverage origin; equal group within origin; equal subrecord within group; duration-normalized MSE',
        source_conditions={'previous':'All previous single-joint data through Nov 6, including high-speed retests where available','coverage':'Current table-supported hand-pressed single-joint recordings'},
        validation_group=7,holdout_used_for_parameter_selection=False,deferred_joints=['R1','R2','R3','R4','R5'],
        collected_joints=JOINTS,pending_transfer_joints=[j for j in JOINTS if j not in joints],
        raw_data_edited=False,hardware_or_training_modified=False,joints={})
    for joint in joints:
        roles={'fit':[],'validation':[]};m['joints'][joint]=roles
        prior,prior_path=(retest,retest_path) if joint in retest['joints'] else (old,previous_path)
        for role in roles:
            for e in prior['joints'][joint][role]:
                name=e.get('name',e.get('record'));assert name
                src=prior_path.parent/e['file'];assert digest(src)==e['sha256'];dest=Path(joint)/role/('previous_'+name+'.pt')
                (out/dest).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,out/dest)
                roles[role].append(dict(joint=joint,origin='previous',name='previous_'+name,group=e['group'],
                    contract_origin='previous_highspeed' if e.get('origin')=='highspeed' else 'previous',
                    original_origin=e.get('origin','previous'),file=str(dest),sha256=digest(out/dest),
                    raw_sha256=e['raw_sha256'],raw_recording=e.get('raw_recording',e.get('raw_directory',e.get('raw_folder')))))
        for name,step,folder,source_manifest in selected_records(raw_root,inv,joint):
            d=convert(folder,allow_base_motion=True);role=d['dataset_use'];check_dataset_use(d,'fit' if role=='fit' else 'validate')
            if d['contract']!=current:raise ValueError('Coverage contract changed')
            for key,value in list(d.items()):
                if isinstance(value,np.ndarray):d[key]=torch.as_tensor(value,dtype=torch.float64 if key=='time' else torch.float32)
            dest=Path(joint)/role/('coverage_'+name+'.pt');(out/dest).parent.mkdir(parents=True,exist_ok=True);torch.save(d,out/dest)
            roles[role].append(dict(joint=joint,origin='coverage',name=name,group=step['group'],role=step['role'],file=str(dest),
                sha256=digest(out/dest),raw_sha256=d['quality']['raw_sha256'],raw_directory=str(folder),
                manifest_sha256=digest(folder/'manifest.json'),samples=len(d['time']),quality=d['quality'],wave=source_manifest['chirp']))
        print('[dataset]',joint,'fit',len(roles['fit']),'validation',len(roles['validation']),flush=True)
    validate_manifest(m);write(out/'manifest.json',m)
    for j in joints:
        for role in ('fit','validation'):load_records(out/'manifest.json',j,role)
    write(out/'completed.json',dict(passed=True,manifest_sha256=digest(out/'manifest.json'),joint_order=joints,new_records=17*len(joints),
        fit_records=sum(len(m['joints'][j]['fit']) for j in joints),validation_records=sum(len(m['joints'][j]['validation']) for j in joints),
        new_fit_records=14*len(joints),new_validation_records=3*len(joints),
        previous_fit_records=sum(PREVIOUS_COUNTS[j][0] for j in joints),previous_validation_records=sum(PREVIOUS_COUNTS[j][1] for j in joints)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--raw-root',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--joints',nargs='+',choices=JOINTS);a=p.parse_args()
    build(a.inventory,a.raw_root,a.previous,a.output,a.joints)
