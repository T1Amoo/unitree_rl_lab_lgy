"""Immutable old/new records with group-balanced scoring and a held-out group 7."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import torch
from dataset import convert, check_dataset_use
from protocol import ROOT, NAMES, DT
from replay_support import replay_inputs

JOINTS = ['L4', 'L6', 'R4', 'R6']
RUNS = dict(L4='20261106_161030_highspeed_retest', L6='20261106_162721_highspeed_retest',
            R4='20261106_165011_highspeed_retest', R6='20261106_163852_highspeed_retest')
FORMAT = 'w1196_pace_retest_v1'


def hardware_signature(contract):
    # These four fields describe the old simulation fit, not motor firmware settings.
    ignored={'armature','friction','dynamic_friction','viscous_friction','hashes'}
    return {**{k:v for k,v in contract.items() if k not in ignored},
            'hardware_asset_hashes':{k:v for k,v in contract['hashes'].items()
                                     if k.endswith('.usd') or k.endswith('motors.yaml')}}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, d):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False)+'\n');tmp.replace(p)


def weights(entries):
    """Equal origin, then equal group, then equal subrecord (independent of duration)."""
    origins=sorted(set(e['origin'] for e in entries));result=[]
    for e in entries:
        groups={x['group'] for x in entries if x['origin']==e['origin']}
        n=sum(x['origin']==e['origin'] and x['group']==e['group'] for x in entries)
        result.append(1/(len(origins)*len(groups)*n))
    return torch.tensor(result,dtype=torch.float64)


def validate_manifest(m):
    if m['format']!=FORMAT or m['joint_order']!=JOINTS:raise ValueError('Unexpected retest format/joints')
    all_entries=[]
    for joint in JOINTS:
        for role in ('fit','validation'):
            es=m['joints'][joint][role]
            for origin in ('previous','highspeed'):
                chosen=[e for e in es if e['origin']==origin]
                expected=set(range(1,7)) if role=='fit' else {7}
                if {e['group'] for e in chosen}!=expected:raise ValueError('Group/role leakage or missing group')
            if abs(float(weights(es).sum())-1)>1e-12:raise ValueError('Bad weights')
            all_entries.extend(es)
    for key in ('sha256','raw_sha256','file'):
        values=[e[key] for e in all_entries]
        if len(set(values))!=len(values):raise ValueError('Duplicate recording/leakage: '+key)


def load_records(path,joint,role):
    path=Path(path);m=json.loads(path.read_text());validate_manifest(m)
    records=[]
    for entry in m['joints'][joint][role]:
        p=(path.parent/entry['file']).resolve()
        if not p.is_relative_to(path.parent.resolve()) or digest(p)!=entry['sha256']:raise ValueError('Changed/outside recording')
        d=torch.load(p,map_location='cpu',weights_only=True)
        if d['contract']!=m['source_contracts'][entry['origin']] or hardware_signature(d['contract'])!=hardware_signature(m['contract']) or d['joint_names']!=NAMES or d['active_joint']!=joint:raise ValueError('Contract mismatch')
        if d['source']!='real_robot' or d['dataset_use']!=role:raise ValueError('Role/source mismatch')
        check_dataset_use(d,'fit' if role=='fit' else 'validate')
        if d['quality']['raw_sha256']!=entry['raw_sha256']:raise ValueError('Raw provenance mismatch')
        n=len(d['time'])
        for key in ('dof_pos','des_dof_pos','dof_vel'):
            if d[key].shape!=(n,12) or not torch.isfinite(d[key]).all():raise ValueError('Bad tensor')
        if n<2 or not torch.isfinite(d['time']).all() or not torch.allclose(torch.diff(d['time']).double(),torch.full((n-1,),DT,dtype=torch.float64),atol=1e-7,rtol=0):raise ValueError('Bad timebase')
        quat=torch.tensor(d['base_quaternion'])
        if quat.shape!=(4,) or not torch.isfinite(quat).all() or abs(float(quat.norm())-1)>1e-4:raise ValueError('Bad quaternion')
        replay_inputs(d);records.append((entry,d))
    return records


def balanced_scores(per_clip,entries,device=None):
    """Reduce [clip,candidate] independent of padding and group subrecord count."""
    joint_ids=torch.tensor([JOINTS.index(e['joint']) for e in entries],device=per_clip.device)
    result=[]
    for j in range(len(JOINTS)):
        ids=[i for i,e in enumerate(entries) if e['joint']==JOINTS[j]]
        w=weights([entries[i] for i in ids]).to(device=per_clip.device,dtype=per_clip.dtype)
        result.append((per_clip[joint_ids==j]*w[:,None]).sum(0))
    return torch.stack(result)


def build(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    old_path=ROOT/'data/w1196_pace/fit_dataset_20261105/manifest.json'
    old=json.loads(old_path.read_text())
    manifest=dict(format=FORMAT,joint_order=JOINTS,contract=old['contract'],joints={},source_contracts={'previous':old['contract']},
        source_manifest_sha256=digest(old_path),validation_group=7,
        weighting='Equal previous/highspeed origin; equal groups within origin; equal subrecords within group',
        base_motion='Exploratory fixed-base approximation, warnings retained; no new quality weights',
        hardware_or_training_modified=False)
    for joint in JOINTS:
        directory=out/joint;directory.mkdir();entry_by_role={'fit':[],'validation':[]}
        for role in entry_by_role:
            for old_entry in old['joints'][joint][role]:
                src=old_path.parent/old_entry['file'];assert digest(src)==old_entry['sha256']
                target=directory/f"previous_{old_entry['group']:02d}.pt";shutil.copy2(src,target)
                entry_by_role[role].append(dict(file=str(target.relative_to(out)),joint=joint,origin='previous',
                    group=old_entry['group'],record=target.stem,sha256=digest(target),raw_sha256=old_entry['raw_sha256']))
        run=ROOT/'data/w1196_pace/robot_snapshot_20261106'/joint/RUNS[joint]
        seq=json.loads((run/'sequence.json').read_text());assert seq['status']=='complete' and not seq['synthetic']
        for g in seq['groups']:
            folder=run/g['directory'];d=convert(folder,allow_base_motion=True)
            assert hardware_signature(d['contract'])==hardware_signature(old['contract']), 'Changed hardware/model contract'
            if 'highspeed' not in manifest['source_contracts']:
                manifest['source_contracts']['highspeed']=d['contract']
                for relative,expected in d['contract']['hashes'].items():assert digest(ROOT/relative)==expected,relative
            assert d['contract']==manifest['source_contracts']['highspeed']
            role='validation' if g['group']==7 else 'fit';assert d['dataset_use']==role
            for key in ('time','dof_pos','des_dof_pos','dof_vel'):
                d[key]=torch.as_tensor(d[key],dtype=torch.float64 if key=='time' else torch.float32)
            target=directory/('highspeed_'+g['directory']+'.pt');torch.save(d,target)
            entry_by_role[role].append(dict(file=str(target.relative_to(out)),joint=joint,origin='highspeed',
                group=g['group'],record=g['directory'],sha256=digest(target),raw_sha256=d['quality']['raw_sha256'],
                quality=d['quality'],raw_folder=str(folder.relative_to(ROOT))))
        manifest['joints'][joint]=entry_by_role
        print(joint,{role:len(es) for role,es in entry_by_role.items()},flush=True)
    validate_manifest(manifest);write(out/'manifest.json',manifest)
    for joint in JOINTS:
        for role in ('fit','validation'):load_records(out/'manifest.json',joint,role)
    write(out/'completed.json',dict(manifest_sha256=digest(out/'manifest.json'),
        fit_records=sum(len(x['fit']) for x in manifest['joints'].values()),
        validation_records=sum(len(x['validation']) for x in manifest['joints'].values()),passed=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.output)
