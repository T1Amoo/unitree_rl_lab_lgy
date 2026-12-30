"""Frozen R1 frequency-family validation design restricted to original groups 1-6."""
import math

FAMILIES = {
    'low_frequency': ['02_workpoint_1','02_workpoint_2','02_workpoint_3','03_range_chirp'],
    'two_hz': ['01_reference','04_speed_1','04_speed_2','04_speed_3','06_repeat_reference','06_repeat_fast'],
    'high_frequency': ['05_frequency_2','05_frequency_3','05_multisine'],
}


def group_weights(entries, selected):
    """Equal represented groups, then equal subrecords; withheld entries get zero."""
    groups={e['group'] for e in entries if e['name'] in selected}
    if not groups:return [0.]*len(entries)
    return [1/(len(groups)*sum(x['group']==e['group'] and x['name'] in selected for x in entries))
            if e['name'] in selected else 0. for e in entries]


def design(entries):
    names={e['name'] for e in entries}
    assert len(entries)==14 and len(names)==14
    assert {e['group'] for e in entries}==set(range(1,7))
    assert all(e['joint']=='R1' and e.get('role')==('repeatability' if e['group']==6 else 'fit') for e in entries)
    assert set().union(*map(set,FAMILIES.values()))==names-{'05_frequency_1'}
    cases=[]
    for ceiling in (3.,6.):
        for fold,held in [('all_fit',[]),*FAMILIES.items()]:
            held=set(held);train=names-held
            tw=group_weights(entries,train);vw=group_weights(entries,held)
            assert math.isclose(sum(tw),1.) and (not held or math.isclose(sum(vw),1.))
            assert all(a*b==0 for a,b in zip(tw,vw))
            # The repeated 2 Hz records must never straddle train/test.
            for x,y in [('01_reference','06_repeat_reference'),('04_speed_3','06_repeat_fast')]:
                assert (x in held)==(y in held)
            cases.append(dict(name=f'visc{int(ceiling)}_{fold}',viscous_upper=ceiling,fold=fold,
                train_names=[e['name'] for e in entries if e['name'] in train],
                validation_names=[e['name'] for e in entries if e['name'] in held],
                train_weights=tw,validation_weights=vw,
                initialization='current all-fit R1' if not held else 'fixed nominal hardware prior, not fitted on withheld R1 clips'))
    return dict(cases=cases,group7_opened=False,group7_used_for_selection=False,
        nominal_cv_initial=[.0509,0.,.5,0.],
        high_frequency_holdout_includes_multisine_harmonic_near_4hz=True,
        original_first_frequency_1p667_hz_used_as_training_anchor=True,
        weighting='Per-fold equal represented original groups, then subrecords; compare fold MSEs with equal fold weight',
        limitations='Frequency and fixture/body dynamics covary; this diagnoses model sensitivity and does not establish true physical friction or causal sway effects.')
