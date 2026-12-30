"""V2 supervisor: restart Stage I from flat 49500, gait-quality-gated transition."""
import argparse
import json
import signal
import traceback
from pathlib import Path
import pipeline
from evaluation_v2 import cells,cell_pass
from revision_v2_math import REVISION_DETAIL


class PipelineV2(pipeline.Pipeline):
    def __init__(self,args):
        super().__init__(args)
        self.state.update(experiment='humoslope_v2',revision='v2',criteria=cells(),
            criteria_scope='First-episode all-direction flat gait plus longitudinal held-out ramps; not hardware acceptance',
            initial_actor_reason='Validated V8 flat 49500; discard V1 gait and old critic/optimizer',
            stage2_checks=[],stage2_consecutive_failures=0, revision_detail=REVISION_DETAIL,
            quality_failure_action='warn_and_continue', warnings=[],
            flat_check_interval=500, flat_checks=[], flat_consecutive_failures={'1':0,'2':0})
        pipeline.write(self.root/'plan.json',self.state);self.save()
        self.last_stage2_check=0
        self.last_flat_check={1:0,2:0}
        if getattr(args,'resume_stage1',False):
            import torch
            source=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            self.last_flat_check[1]=int(source['iter'])
            self.state.update(initialization='full_stage1_resume',resume_iteration=int(source['iter']),
                initial_actor_reason='Continue saved Stage-I actor, critic and optimizer; flat posture/slip reward correction')
            pipeline.write(self.root/'plan.json',self.state);self.save()

    def command(self,*args,**kwargs):
        cmd=super().command(*args,**kwargs)+['--revision','v2']
        if getattr(self.a,'resume_stage1',False) and args[0]=='train' and args[1]==1:
            cmd+=['--resume-training']
        return cmd

    def assess(self,checkpoint,index,stage=1,flat_only=False):
        selected=[c for c in cells() if c['grade']==0] if flat_only else cells()
        checkdir=(self.root/'flat_checks'/f'stage{stage}'/f'{index:06d}' if flat_only else
                  self.root/('checks' if stage==1 else 'stage2_checks')/f'{index:06d}')
        checkdir.mkdir(parents=True)
        result=dict(iteration=index,stage=stage,checkpoint=str(checkpoint),
                    checkpoint_sha256=pipeline.hashlib.sha256(checkpoint.read_bytes()).hexdigest(),cells=[])
        seed=42+len(self.state['flat_checks'] if flat_only else (self.state['checks'] if stage==1 else self.state['stage2_checks']))
        for i,cell in enumerate(selected):
            self.save(status='evaluating',evaluation_stage=stage,evaluation_iteration=index,evaluation_cell=cell['name'])
            output=checkdir/f'cell_{i}_{cell["name"]}'
            extra=['--num-envs',32,'--seed',seed,'--eval-grade',cell['grade'],
                   '--eval-profile',cell['profile'],'--eval-speed',cell['speed'],'--eval-friction',.6,
                   '--eval-command',*cell['command']]
            if stage==2: extra+=['--swing-fit',self.state['swing_fit']]
            cmd=self.command('evaluate',stage,output,checkpoint,*extra)
            self.auxiliary(cmd,output,'evaluation.json')
            report=json.loads((output/'evaluation.json').read_text());passed=cell_pass(report,cell)
            result['cells'].append(dict(criteria=cell,passed=passed,result=str(output/'evaluation.json'),
                metrics={k:report[k] for k in ('success_rate','cycle_velocity_rmse_mps','tilt_rms_deg','mean_clearance_cycle_peak_m')}))
            if not passed:break
        result['passed']=len(result['cells'])==len(selected) and all(c['passed'] for c in result['cells'])
        pipeline.write(checkdir/'decision.json',result)
        return result

    def quality_warning(self, stage, index, message):
        warning=dict(stage=stage,iteration=index,message=message,epoch=pipeline.time.time())
        self.state.setdefault('warnings',[]).append(warning)
        self.save(status='training',stage=stage,last_quality_warning=warning)
        print('[QUALITY WARNING] '+json.dumps(warning),flush=True)

    def training_check(self,checkpoint,index,stage):
        if index < self.last_flat_check[stage]+500 or not checkpoint:
            return
        if pipeline.time.time()-checkpoint.stat().st_mtime < 15:
            return
        self.child.send_signal(signal.SIGSTOP)
        try:
            try:
                report = self.assess(checkpoint,index,stage=stage,flat_only=True)
            except Exception:
                report=dict(iteration=index,stage=stage,passed=False,error=traceback.format_exc())
            self.state['flat_checks'].append(report)
            key=str(stage)
            self.state['flat_consecutive_failures'][key] = 0 if report['passed'] else self.state['flat_consecutive_failures'][key]+1
            self.last_flat_check[stage]=index
            self.save(status='training',stage=stage)
        finally:
            if self.child.poll() is None:self.child.send_signal(signal.SIGCONT)
        if not report['passed']:
            self.quality_warning(stage,index,'Flat check failed; continue training. This check cannot stop training or qualify a stage transition.')

    def stage2_check(self,checkpoint,index):
        self.training_check(checkpoint,index,stage=2)
        if index<self.last_stage2_check+self.a.eval_interval:return
        if not checkpoint or pipeline.time.time()-checkpoint.stat().st_mtime<15:return
        self.child.send_signal(signal.SIGSTOP)
        try:
            try:
                report=self.assess(checkpoint,index,stage=2)
            except Exception:
                report=dict(iteration=index,stage=2,passed=False,error=traceback.format_exc())
            self.state['stage2_checks'].append(report)
            self.state['stage2_consecutive_failures']=0 if report['passed'] else self.state['stage2_consecutive_failures']+1
            self.last_stage2_check=index
            self.save(status='training',stage=2)
        finally:
            if self.child.poll() is None:self.child.send_signal(signal.SIGCONT)
        if not report['passed']:
            self.quality_warning(2,index,'Stage-II quality check failed; continue training and retain evaluation evidence.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('output','pace-package','checkpoint'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--resume-stage1',action='store_true')
    p.add_argument('--num-envs',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=100000)
    p.add_argument('--min-stage1',type=int,default=5000)
    p.add_argument('--eval-interval',type=int,default=5000)
    a=p.parse_args()
    if min(a.num_envs,a.iterations,a.min_stage1,a.eval_interval)<1:p.error('Positive counts required')
    pipeline.os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    obj=PipelineV2(a)
    try:obj.run()
    except BaseException:obj.save(status='failed',error=traceback.format_exc());raise
    finally:obj.stop_child()


if __name__=='__main__':main()
