import pytest
from watch_joint_queue import progress,queue_from,support_label,Watcher


def sequence(state='running',done=None):
    names=['01_reference','02_workpoint_1']
    done=names if done is None else done
    return dict(status=state,completed_records=done,groups=[dict(directory=n,group=i+1,
        status='complete' if n in done else 'running') for i,n in enumerate(names)])


def test_handoff_requires_terminal_completion_including_return():
    names=['01_reference','02_workpoint_1']
    for state in ['waiting','running','intermission','returning','settling','aborted']:
        assert not progress(sequence(state),names)['handoff_allowed']
    assert progress(sequence('complete'),names)['handoff_allowed']
    with pytest.raises(ValueError):progress(sequence('complete',names[:1]),names)
    with pytest.raises(ValueError):progress(sequence('running',names+names[:1]),names)


def test_partial_status_and_left_leg_scope():
    r=progress(sequence('running',['01_reference']),['01_reference','02_workpoint_1'])
    assert r['remaining']==1 and r['completed_groups']==[1] and r['current']=='02_workpoint_1'
    assert queue_from('L3')==['L3','L4','L5','L6']
    assert queue_from('L6')==['L6']
    with pytest.raises(ValueError):queue_from('R1')


def test_handoff_rejects_abort_before_any_signal(monkeypatch):
    watcher=object.__new__(Watcher);watcher.output='unused';watcher.joint='L3'
    watcher.assert_runtime=lambda:None;watcher.check_sources=lambda:None
    from pathlib import Path
    watcher.output=Path('unused')
    monkeypatch.setattr('watch_joint_queue.read',lambda _:sequence('aborted'))
    monkeypatch.setattr('watch_joint_queue.load_plan',lambda _:({},[dict(name='01_reference'),dict(name='02_workpoint_1')]))
    def forbidden(*args,**kwargs):raise AssertionError('Must not issue process commands for an aborted joint')
    monkeypatch.setattr('watch_joint_queue.os.kill',forbidden)
    monkeypatch.setattr('watch_joint_queue.subprocess.run',forbidden)
    with pytest.raises(RuntimeError,match='complete records'):watcher.handoff('L4')


def test_single_joint_mode_never_infers_a_next_joint():
    assert queue_from('R6',single_joint=True)==['R6']
    assert queue_from('L3',single_joint=True)==['L3']
    with pytest.raises(ValueError):queue_from('R6')
    with pytest.raises(ValueError):queue_from('L7',single_joint=True)


def test_explicit_right_leg_then_adjusted_left_ankle_queue():
    order=['R1','R2','R3','R4','R5','L6']
    assert queue_from('R1',explicit_queue=order)==order
    for invalid in [[],['R2','R1'],['R1','R1'],['R1','L7']]:
        with pytest.raises(ValueError):queue_from('R1',explicit_queue=invalid)
    with pytest.raises(ValueError):queue_from('R1',single_joint=True,explicit_queue=order)


def test_support_pose_changes_side_without_changing_motion_settings():
    from types import SimpleNamespace
    assert support_label(SimpleNamespace(joint='R5',support_joint='L2',support_degrees=90))=='L2plus90'
    assert support_label(SimpleNamespace(joint='L6',support_joint='R2',support_degrees=-90))=='R2minus90'
    with pytest.raises(RuntimeError):
        support_label(SimpleNamespace(joint='L6',support_joint='L2',support_degrees=90))
