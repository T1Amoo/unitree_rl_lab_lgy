"""The seven-recording plan. Definitions only; no device access."""
from dataclasses import replace
from protocol import Chirp

SEQUENCE_NAMES=('baseline7','highfreq3')


def plan_for(name, joint, *, fast_mock=False):
    if name not in SEQUENCE_NAMES:
        raise ValueError('Unknown recording sequence: '+str(name))
    plan=baseline7(joint,fast_mock=fast_mock)
    return plan[4:] if name=='highfreq3' else plan


def baseline7(joint, *, fast_mock=False):
    rows=[('01_low_frequency','fit',.03,.1,1.,20.,2.),
          ('02_2Hz_A005','fit',.05,2.,2.,20.,3.),
          ('03_2Hz_A005_repeat','repeatability',.05,2.,2.,20.,3.),
          ('04_2Hz_A003','fit',.03,2.,2.,20.,3.),
          ('05_3Hz_A003','fit',.03,3.,3.,20.,3.),
          ('06_4Hz_A003','fit',.03,4.,4.,20.,3.),
          ('07_holdout_chirp','holdout',.025,.3,3.7,30.,3.)]
    result=[]
    for name,role,amp,f0,f1,duration,taper in rows:
        # Both L2 and R2 nominal 4 Hz / .03 rad reach 1.558 rad/s, above the existing
        # 1.5 rad/s guard. Keep the 2/3/4 Hz comparison at one smaller amplitude.
        if joint in ('L2','R2') and name in ('04_2Hz_A003','05_3Hz_A003','06_4Hz_A003'):
            name=name.replace('A003','A0025');amp=.025
        spec=Chirp(joint=joint,amplitude=amp,f0=f0,f1=f1,duration=duration,taper=taper)
        if fast_mock:spec=replace(spec,duration=3. if role=='holdout' else 2.,before=1.,after=1.,taper=.5)
        result.append((name,role,spec))
    return result
