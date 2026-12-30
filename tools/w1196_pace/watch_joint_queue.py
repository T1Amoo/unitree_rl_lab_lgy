"""Watch an explicit joint queue with operator-triggered motion at each handoff."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'deploy'))
from terminal_launch import node_shell
from coverage_campaign import (Controller, ENVELOPES, PROFILE, READINESS, contract,
    completed_records, fingerprint, load_plan, verify_readiness, RUNTIME_GUARD_REVISION)
from protocol import NAMES


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path); temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def queue_from(joint, *, single_joint=False, explicit_queue=None):
    if explicit_queue is not None:
        order = list(explicit_queue)
        if single_joint or not order or len(order) != len(set(order)):
            raise ValueError('Use one nonempty queue with no repeated joints')
        if any(item not in NAMES for item in order) or order[0] != joint:
            raise ValueError('Queue must start at the current joint and contain known joints only')
        return order
    if single_joint:
        if joint not in NAMES:raise ValueError('Unknown joint')
        return [joint]
    order = ['L3', 'L4', 'L5', 'L6']
    if joint not in order:
        raise ValueError('This attended tabletop queue covers L3 through L6 only')
    return order[order.index(joint):]


def support_label(controller):
    joint = 'R2' if controller.joint.startswith('L') else 'L2'
    degrees = -90 if controller.joint.startswith('L') else 90
    if (controller.support_joint, controller.support_degrees) != (joint, degrees):
        raise RuntimeError('Queue requires the reviewed opposite-leg support pose')
    return joint + ('minus90' if degrees < 0 else 'plus90')


def progress(sequence, expected):
    done = sequence.get('completed_records', [])
    if len(done) != len(set(done)) or not set(done) <= set(expected):
        raise ValueError('Invalid completed-record list')
    groups = sequence['groups']
    if len({g['directory'] for g in groups}) != len(groups):
        raise ValueError('Duplicate current record')
    group_done = sorted({g['group'] for g in groups
                         if all(x['directory'] in done for x in groups if x['group'] == g['group'])})
    current = next((g['directory'] for g in groups if g['status'] not in ('complete', 'planned')), None)
    complete = (sequence['status'] == 'complete' and set(done) == set(expected)
                and all(g['status'] == 'complete' for g in groups))
    if sequence['status'] == 'complete' and not complete:
        raise ValueError('Complete status without all complete records')
    return dict(state=sequence['status'], completed=len(done), total=len(expected),
                remaining=len(expected)-len(done), completed_groups=group_done,
                current=current, reason=sequence.get('reason'), handoff_allowed=complete)


def same_process(record):
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    proc = Path('/proc') / str(record['pid'])
    try:
        stat = proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        argv = proc.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return False
    return (record['boot_id'] == boot and stat[0] != 'Z'
            and stat[19] == record['start_ticks'] and argv == record['argv'])


class Watcher:
    def __init__(self, args):
        self.args = args; self.runtime = ROOT / 'deploy/pace_runtime'
        self.output = args.start_output.resolve(); self.current = read(self.runtime/'PACE_collector.json')
        self.joint = self.current['argv'][self.current['argv'].index('--joint')+1]
        self.queue = queue_from(self.joint,single_joint=args.single_joint,explicit_queue=args.queue)
        self.finished = []; self.index = 0
        self.context = read(args.experiment_context) if args.experiment_context else {}
        if self.context and (self.context.get('boot_id') != args.boot_id
                or self.context.get('joint_queue') != self.queue):
            raise ValueError('Experiment context does not match this boot and queue')
        self.hardware = {name: read(self.runtime/(name+'.json')) for name in ('PACE_Gamepad','PACE_IMU','PACE_motors')}
        self.sources = verify_readiness()['source_sha256'].copy()
        self.cfg = contract(); self.last = None
        controller=Controller(self.joint,self.cfg,*ENVELOPES[int(self.joint[1:])]['clearance'])
        self.assert_runtime()
        assert Path(self.current['argv'][self.current['argv'].index('--output')+1]).resolve() == self.output
        args.report.mkdir(parents=True, exist_ok=False)
        write(args.report/'authorization_scope.json', dict(boot=args.boot_id, launch_id=args.launch_id,
            initial_collector=self.current, hardware=self.hardware, queue=self.queue,
            sources=self.sources, watcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            operator_motion_buttons_required=True, support_joint=controller.support_joint,
            support_degrees=controller.support_degrees, single_joint=args.single_joint,
            experiment_context=self.context,
            restart_policy='no automatic restart or adoption of another collector'))
        self.record_context(controller)

    def record_context(self, controller):
        support_label(controller)
        context = dict(actual_fixture='table_supported_hand_pressed',
            active_joints=[controller.joint],support_joint=controller.support_joint,
            support_degrees=controller.support_degrees,
            provenance='Operator authorized next-joint preparation after normal completion',
            runtime_guard_revision=RUNTIME_GUARD_REVISION,operator_motion_buttons_required=True,
            frozen_plan_fixture_label='suspended_operator_steadies_waist',
            session_context=self.context)
        if controller.joint == 'L6' and 'L6_mechanical_change' in self.context:
            context['mechanical_change'] = self.context['L6_mechanical_change']
        write(self.output/'experiment_context_table_pressed.json',context)

    def tmux(self, *args):
        return subprocess.check_output(['tmux', *args], text=True).strip()

    def assert_hardware(self):
        if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != self.args.boot_id:
            raise RuntimeError('Robot rebooted; queue cancelled')
        if self.tmux('show-options','-qv','-t','w1196_pace','@w1196_launch_id') != self.args.launch_id:
            raise RuntimeError('PACE session changed')
        for name, record in self.hardware.items():
            if read(self.runtime/(name+'.json')) != record or not same_process(record):
                raise RuntimeError('Hardware process changed: '+name)

    def assert_runtime(self):
        self.assert_hardware()
        if read(self.runtime/'PACE_collector.json') != self.current or not same_process(self.current):
            raise RuntimeError('Collector changed or exited; no automatic adoption/restart')

    def status(self, phase, **extra):
        row = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), watcher_pid=os.getpid(),
                   phase=phase, joint=self.joint, output=str(self.output), queue=self.queue,
                   finished=self.finished, report=str(self.args.report), **extra)
        write(self.runtime/'joint_queue_status.json',row)
        write(self.args.report/'status.json',row)
        key = (phase,self.joint,json.dumps(extra,sort_keys=True))
        if key != self.last:
            with (self.args.report/'events.jsonl').open('a') as stream:
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(json.dumps(row,ensure_ascii=False),flush=True); self.last = key

    def check_sources(self):
        if verify_readiness()['source_sha256'] != self.sources or contract() != self.cfg:
            raise RuntimeError('Prepared code or hardware contract changed; queue cancelled')

    def handoff(self, next_joint):
        self.assert_runtime(); self.check_sources()
        sequence = read(self.output/'sequence.json')
        expected = [s['name'] for s in load_plan(self.joint)[1]]
        if not progress(sequence,expected)['handoff_allowed']:
            raise RuntimeError('Handoff requires complete records and finished final return')
        self.status('validating_completed_joint',progress=progress(sequence,expected))
        os.kill(self.current['pid'],signal.SIGINT)
        for _ in range(100):
            if not same_process(self.current) and self.tmux('display-message','-p','-t','w1196_pace:3','#{pane_dead}')=='1':
                break
            time.sleep(.1)
        else:
            raise RuntimeError('Completed collector did not close')
        records = completed_records(self.output,self.joint)
        if set(records) != set(expected):
            raise RuntimeError('Completed raw dataset incomplete')
        write(self.args.report/(self.joint+'_complete.json'),dict(output=str(self.output),records=records))
        self.finished.append(self.joint)
        self.assert_hardware(); self.check_sources()
        controller = Controller(next_joint,self.cfg,*ENVELOPES[int(next_joint[1:])]['clearance'])
        label = support_label(controller)
        output = self.output.parent.parent/next_joint/(time.strftime('%Y%m%d_%H%M%S')+'_coverage_v8_table_'+label+'_auto')
        output.parent.mkdir(parents=True,exist_ok=True)
        if output.exists():
            raise RuntimeError('Refusing to reuse a recording directory')
        python=ROOT/'deploy/.venv/bin/python'
        command=[python,ROOT/'tools/w1196_pace/coverage_collect.py','--joint',next_joint,'--execute',
                 '--lower',str(controller.lower),'--upper',str(controller.upper),'--output',output]
        shell=node_shell(ROOT/'deploy',python,'PACE collector',command,runtime_name='pace_runtime')
        subprocess.run(['tmux','respawn-window','-t','w1196_pace:3','bash','-c',shell],check=True)
        for _ in range(300):
            if (output/'sequence.json').exists(): break
            time.sleep(.1)
        else: raise RuntimeError('Next collector did not initialize')
        current=read(self.runtime/'PACE_collector.json')
        if current['argv'] != [str(x) for x in command] or not same_process(current):
            raise RuntimeError('Next collector identity mismatch')
        self.current=current; self.output=output; self.joint=next_joint; self.index+=1
        self.record_context(controller)
        self.status('awaiting_operator_buttons',instructions='LB+START 回位，松开并等就绪后 START 开测')
        subprocess.run(['tmux','display-message','-d','15000','已切到 '+next_joint+'；LB+START 回位，再 START 开测'],check=False)

    def run(self):
        try:
            while True:
                self.assert_runtime()
                seq=read(self.output/'sequence.json')
                if seq['joint']!=self.joint or seq['format']!=PROFILE or seq['plan_sha256']!=fingerprint():
                    raise RuntimeError('Sequence identity changed')
                state=progress(seq,[s['name'] for s in load_plan(self.joint)[1]])
                self.status('monitoring',progress=state)
                if state['state']=='aborted':
                    self.status('stopped_on_abort',progress=state); return 2
                if state['handoff_allowed']:
                    if self.index+1==len(self.queue):
                        self.finished.append(self.joint)
                        self.status('joint_complete' if self.args.single_joint else 'queue_complete',progress=state); return 0
                    self.handoff(self.queue[self.index+1])
                time.sleep(3)
        except KeyboardInterrupt:
            self.status('monitor_stopped_by_operator'); return 130
        except Exception as exc:
            self.status('stopped_on_error',error=str(exc)); return 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start-output',type=Path,required=True)
    p.add_argument('--boot-id',required=True);p.add_argument('--launch-id',required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--single-joint',action='store_true',help='Monitor only this joint; never launch a next collector')
    p.add_argument('--queue',nargs='+',choices=NAMES,help='Explicit order, beginning with the current joint')
    p.add_argument('--experiment-context',type=Path,help='Session fixture and mechanical adjustment metadata')
    args=p.parse_args()
    lock=(ROOT/'deploy/pace_runtime/joint_queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return Watcher(args).run()


if __name__=='__main__':
    raise SystemExit(main())
