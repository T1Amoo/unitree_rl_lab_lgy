"""Exercise actor recovery/warmup and real isolated process handoff failure paths."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import torch
from torch import nn
import adaptation as a
import handoff as h

ROOT=Path(__file__).resolve().parents[2]


def transfer_test(folder):
    policy=nn.Module()
    policy.actor=nn.Sequential(nn.Linear(705,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
                              nn.Linear(256,128),nn.ELU(),nn.Linear(128,12))
    policy.critic=nn.Linear(5,1)
    policy.std=nn.Parameter(torch.full((12,),.15))
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-5)
    alg=SimpleNamespace(policy=policy,optimizer=optimizer)
    x=torch.randn(8,705);v=torch.randn(8,5)
    def update():
        optimizer.zero_grad()
        loss=policy.actor(x).square().mean()+policy.critic(v).square().mean()+policy.std.square().mean()
        loss.backward();optimizer.step();return {'loss':float(loss)}
    alg.update=update
    runner=SimpleNamespace(alg=alg,current_learning_iteration=0)
    proof=a.install(runner,ROOT/'deploy/policies/w1196_baseline2_colleague_91600',folder,{'policy':x},2)
    before={k:p.detach().clone() for k,p in policy.actor.state_dict().items()}
    for _ in range(2):alg.update()
    for k,p in policy.actor.state_dict().items():torch.testing.assert_close(p,before[k],atol=0,rtol=0)
    alg.update()
    assert any(not torch.equal(p,before[k]) for k,p in policy.actor.state_dict().items())
    assert alg.learning_rate==1e-5
    return dict(initial_actor_bitwise=proof['actor_tensors_bitwise_restored'],
                warmup_actor_unchanged=True,actor_updates_after_warmup=True,fixed_finetune_rate=True)


def handoff_test(folder):
    root=folder/'root';root.mkdir();report=folder/'report';report.mkdir()
    script=root/'tools/humoslope/run.py';script.parent.mkdir(parents=True)
    script.write_text('import time\ntime.sleep(60)\n')
    run=root/'old';(run/'stage1').mkdir(parents=True);h.write(run/'status.json',{'latest_iteration':30000})
    ckpt=run/'stage1/model_30000.pt'
    torch.save({'iter':30000,'model_state_dict':{'actor.weight':torch.ones(2,2)}},ckpt)
    os.utime(ckpt,(time.time()-10,time.time()-10))
    processes=[]
    def launch(argv):
        child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        processes.append(child);return h.wait_identity(child.pid,argv)
    parent=launch([sys.executable,'-c','import time;time.sleep(60)'])
    trainer=launch([sys.executable,str(script),'--output',str(run/'stage1')])
    unrelated=launch([sys.executable,str(script),'--output',str(root/'unrelated')])
    newrun=root/'new';finish=root/'finish.py'
    finish.write_text('import pathlib,json,time\np=pathlib.Path('+repr(str(newrun))+');p.mkdir()\n(p/"completed.json").write_text(json.dumps({"iteration":7}))\ntime.sleep(.2)\n')
    plan=dict(root=str(root),python=sys.executable,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        v3_run=str(run),v3_supervisor=parent,v3_trainer=trainer,v4_run=str(newrun),v3_package=str(report/'v3_package'),
        v4_argv=[sys.executable,str(finish)],switch_iteration=30000)
    original_validate=h.validate_plan;original_export=h.export_package
    h.validate_plan=lambda p: {'test_fixture_only':True}
    try:
        wrong=copy.deepcopy(trainer);wrong['start_ticks']=str(int(wrong['start_ticks'])+1)
        h.send(wrong,signal.SIGTERM);assert h.alive(trainer)
        obj=h.Handoff(plan,report);selected=obj.wait_for_checkpoint()
        try:h.stable_checkpoint(ckpt,29900);raise RuntimeError('Wrong iteration accepted')
        except AssertionError:pass
        def fail(*args):raise ValueError('intentional packaging failure')
        h.export_package=fail
        try:obj.freeze_and_stop_v3(selected);raise RuntimeError('Failure expected')
        except ValueError:pass
        time.sleep(.1)
        assert h.alive(parent) and h.alive(trainer)
        assert h.identity(parent['pid'])['state']!='T' and h.identity(trainer['pid'])['state']!='T'
        h.export_package=lambda p,c,d: {'checkpoint_sha256':h.digest(c)}
        obj.freeze_and_stop_v3(selected)
        assert not h.alive(parent) and not h.alive(trainer) and h.alive(unrelated), (h.identity(parent['pid']),h.identity(trainer['pid']),unrelated,h.identity(unrelated['pid']))
        assert ckpt.exists() and json.loads((run/'status.json').read_text())['selected_iteration']==30000
        obj.launch_v4();obj.child.wait(timeout=5);obj.monitor()
        assert obj.state['status']=='complete'
        try:obj.launch_v4();raise RuntimeError('Duplicate launch accepted')
        except AssertionError:pass
        return dict(stale_pid_not_signalled=True,wrong_iteration_rejected=True,
            failed_export_resumes_v3=True,only_selected_processes_stopped=True,
            checkpoint_preserved=True,v4_launch_and_completion=True,duplicate_launch_rejected=True)
    finally:
        h.validate_plan=original_validate;h.export_package=original_export
        for p in processes:
            if p.poll() is None:p.kill()
            p.wait(timeout=5)


if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);one=root/'actor';one.mkdir();two=root/'handoff';two.mkdir()
        result=dict(actor=transfer_test(one),handoff=handoff_test(two))
    print(json.dumps(result,indent=2))
