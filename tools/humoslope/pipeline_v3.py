"""V3 single-stage baseline adaptation; no implicit BSGA transition or early stop."""
import argparse,json,signal,time,traceback,os,hashlib
from pathlib import Path
import pipeline
from evaluation_v3 import cells,assess


class PipelineV3(pipeline.Pipeline):
    def __init__(self,args):
        super().__init__(args)
        self.state.update(experiment='humoslope_v3',revision='v3',automatic_stage2=False,
            criteria=cells(True),quality_failure_action='warn_and_continue',checks=[],
            initialization='frozen V8 flat49500 actor; fresh critic and optimizer',
            flat_teacher=True,minimum_stage1_iterations=None)
        pipeline.write(self.root/'plan.json',self.state);self.save()

    def command(self,*args,**kwargs):
        return super().command(*args,**kwargs)+['--revision','v3']

    def evaluate_cell(self,checkpoint,output,cell,seed):
        cmd=self.command('evaluate',1,output,checkpoint,'--num-envs',32,'--seed',seed,
            '--eval-grade',cell['grade'],'--eval-profile',cell['profile'],'--eval-speed',.3,
            '--eval-friction',cell['friction'],'--eval-command',*cell['command'])
        self.auxiliary(cmd,output,'evaluation.json',timeout=300)
        return json.loads((output/'evaluation.json').read_text())

    def check(self,checkpoint,index):
        full=index%2000<500
        seed=42+(index//500)%2
        out=self.root/'checks'/f'{index:06d}';out.mkdir(parents=True)
        results=[];start=time.monotonic()
        for cell in cells(full):
            # Bound time spent away from training, including evaluation startup.
            if time.monotonic()-start>900:break
            reference=None
            if cell['grade']==0:
                p=self.root/'reference'/f'seed{seed}_{cell["name"]}'
                p.parent.mkdir(exist_ok=True)
                if not (p/'evaluation.json').exists():
                    if p.exists():p=p.with_name(p.name+'_retry_'+str(index))
                    self.evaluate_cell(self.a.checkpoint,p,cell,seed)
                reference=json.loads((p/'evaluation.json').read_text())
            self.save(status='evaluating',evaluation_iteration=index,evaluation_cell=cell['name'])
            r=self.evaluate_cell(checkpoint,out/cell['name'],cell,seed)
            result=assess(r,cell,reference)
            results.append(dict(cell=cell,decision=result,metrics={k:r[k] for k in
                ['success_rate','mean_vx_mps','instant_yaw_tracking_rmse_rps','cycle_yaw_rmse_rps','contact_slip_mps']}))
            # Record all core cells. Full checks can end early after a failed flat cell.
            if full and not result['passed']:break
        result=dict(iteration=index,full=full,seed=seed,checkpoint=str(checkpoint),
            sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),cells=results,
            passed=len(results)==len(cells(full)) and all(r['decision']['passed'] for r in results))
        pipeline.write(out/'decision.json',result)
        return result

    def run(self):
        run=self.launch_train(1,self.a.checkpoint);last=0
        while True:
            time.sleep(20)
            files=[p for p in run.glob('model_*.pt') if time.time()-p.stat().st_mtime>15]
            p=max(files,key=lambda x:int(x.stem.split('_')[-1])) if files else None
            index=int(p.stem.split('_')[-1]) if p else -1
            alive=self.child.poll() is None
            self.save(latest_iteration=index,latest_checkpoint=str(p) if p else None)
            if not alive:
                if (run/'completed.json').exists():self.save(status='complete');return
                raise RuntimeError(f'Trainer exited {self.child.returncode}; inspect stage1.log')
            if index>=last+500:
                self.child.send_signal(signal.SIGSTOP)
                try:
                    try:r=self.check(p,index)
                    except Exception:r=dict(iteration=index,passed=False,error=traceback.format_exc())
                    self.state['checks'].append(r);last=index
                    if not r['passed']:print('[QUALITY WARNING] continuing training; no promotion',json.dumps(r),flush=True)
                finally:
                    if self.child.poll() is None:self.child.send_signal(signal.SIGCONT)
                    self.save(status='training')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['output','checkpoint','pace-package']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=4096);p.add_argument('--iterations',type=int,default=100000)
    a=p.parse_args();a.min_stage1=100000;a.eval_interval=500
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES';obj=PipelineV3(a)
    def shutdown(sig,frame):raise KeyboardInterrupt('Supervisor stopped')
    signal.signal(signal.SIGTERM,shutdown)
    try:obj.run()
    except BaseException:obj.save(status='failed',error=traceback.format_exc());raise
    finally:obj.stop_child()


if __name__=='__main__':main()
