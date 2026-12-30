"""Two matched 2 Hz R1 repetitions, attached after the preceding prepared sequence."""
import copy
import hashlib
import json
from protocol import ROOT
import r1_supplement as base
from coverage_campaign import Wave

PROFILE=base.PROFILE
JOINT_CHOICES=['R1']
SUPPORTS_RESUME=False
READINESS=ROOT/'reports/w1196_v8_20261109/r1_warm_repeat_preparation/readiness.json'
contract=base.contract
check_window=base.check_window


def load_plan(joint,*,fast_mock=False):
    plan,old=base.load_plan(joint,fast_mock=fast_mock)
    plan=copy.deepcopy(plan);plan['format']='w1196_r1_2hz_repeat_v1'
    steps=[]
    for i,src in enumerate((old[0],old[-1])):
        step=copy.deepcopy(src);step['name']=f'{i+1:02d}_2Hz_warm_repeat'
        step['group']=1 if i==0 else 6
        step['role']='fit' if i==0 else 'repeatability'
        steps.append(step)
    plan['subrecords']=[{**s,'wave':vars(s['wave'])} for s in steps]
    plan['nominal_seconds']=62
    plan['independent_validation_hz']=None
    plan['selection_rule']='Two additional fit/repeatability records; previous 2.3 Hz holdouts remain reserved.'
    return plan,steps


def fingerprint():
    return hashlib.sha256(json.dumps(load_plan('R1')[0],sort_keys=True).encode()).hexdigest()


class Controller(base.Controller):
    def __init__(self,joint,cfg,lower,upper,*,fast_mock=False):
        super().__init__(joint,cfg,lower,upper,fast_mock=fast_mock)
        self.plan,self.steps=load_plan(joint,fast_mock=fast_mock)
        self.startup_description='R1 2 Hz 重复两段；保持现有 L2 +90° 默认姿态，稳定后单按 START；B 中断。'
        self.prepared_since=None

    def record_metadata(self):
        return {**base.coverage.Controller.record_metadata(self),'supplement':dict(
            format=self.plan['format'],pair_id='2Hz',role_frozen_before_collection=True,
            fixture=self.plan['fixture'],purpose='repeat at current motor temperature',original_group7_used=False)}

    def tick(self,now,latest,*,unique=True):
        # No automatic return motion: accept only the already achieved previous posture.
        # Hold the same prepared target after fresh feedback is stable for two seconds.
        if self.state=='waiting' and unique and self.check(latest,now) is None and self.settled(latest):
            if self.prepared_since is None:self.prepared_since=now
            if now-self.prepared_since>=2.:
                self.state='ready';self.target=self.prepared.copy();self.stable_since=self.prepared_since
                self.emit('record_open',now);self.emit('ready',now)
        elif self.state=='waiting':self.prepared_since=None
        return super().tick(now,latest,unique=unique)


def verify_readiness():
    state=json.loads(READINESS.read_text())
    assert state['offline_prepared'] and state['plan_sha256']==fingerprint()
    for path,sha in state['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
    return state
