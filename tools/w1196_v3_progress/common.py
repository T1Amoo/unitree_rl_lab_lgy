import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def source_files():
    robots=ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots'
    files=[]
    for task in ('w1196_v2','w1196_v3_flatspawn','w1196_v3_progress'):
        files+=list((robots/task).rglob('*.py'))
    files+=list((ROOT/'tools/w1196_v3_progress').glob('*.py'))
    assets=ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196'
    files+=list(assets.glob('*.py'))+list(assets.rglob('*.usd'))
    files+=[ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py']
    return sorted(files)


def source_fingerprint():
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    return digest,hashes


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)
