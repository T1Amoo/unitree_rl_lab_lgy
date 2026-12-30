"""Exercise real tmux PTYs with harmless probes, never ROS or robot commands."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terminal_launch import choose_terminal, start_tmux, cleanup_tmux, has_session, tmux_command


def test_terminal_selection_handles_ssh_and_explicit_override():
    assert choose_terminal('auto', {}) == 'tmux'
    assert choose_terminal('auto', {'DISPLAY': ''}) == 'tmux'
    assert choose_terminal('auto', {'DISPLAY': ':1001'}) == 'gui'
    assert choose_terminal('tmux', {'DISPLAY': ':1001'}) == 'tmux'
    with pytest.raises(RuntimeError, match='DISPLAY'):
        choose_terminal('gui', {})


def test_four_ssh_terminals_have_tty_and_cleanup_checks_identity(tmp_path, monkeypatch):
    monkeypatch.delenv('DISPLAY', raising=False)
    socket='w1196_test_'+uuid.uuid4().hex[:12]
    prefix=tmux_command(socket)
    cwd=tmp_path/'working directory';cwd.mkdir()
    runtime=tmp_path/'runtime'
    jobs=[]
    for i,title in enumerate(('Gamepad','IMU','W1196 motors','W1196 policy')):
        output=tmp_path/f'probe_{i}.json'
        code=('import json,os,pathlib,sys; '
              f'pathlib.Path({str(output)!r}).write_text(json.dumps({{"stdin_tty":os.isatty(0),'
              '"stdout_tty":os.isatty(1),"cwd":os.getcwd(),"pid":os.getpid()})); '
              'input(); print("probe finished",flush=True)')
        jobs.append((title,'exec '+shlex.join([sys.executable,'-u','-c',code])))
    try:
        record=start_tmux(jobs,runtime,cwd,session='probe',socket=socket)
        end=time.monotonic()+10
        while time.monotonic()<end and len(list(tmp_path.glob('probe_*.json')))<4:
            time.sleep(.02)
        results=[json.loads((tmp_path/f'probe_{i}.json').read_text()) for i in range(4)]
        assert all(r['stdin_tty'] and r['stdout_tty'] and r['cwd']==str(cwd) for r in results)
        assert not cleanup_tmux(runtime), 'Live terminals must not be killed by cleanup'
        with pytest.raises(RuntimeError,match='already exists'):
            start_tmux(jobs,runtime,cwd,session='probe',socket=socket)
        windows=subprocess.check_output([*prefix,'list-windows','-t','probe','-F','#{window_id}'],text=True).splitlines()
        assert len(windows)==4
        for window in windows:
            subprocess.run([*prefix,'send-keys','-t',window,'Enter'],check=True)
        end=time.monotonic()+5
        while time.monotonic()<end:
            dead=subprocess.check_output([*prefix,'list-panes','-s','-t','probe','-F','#{pane_dead}'],text=True).splitlines()
            if dead==['1']*4:break
            time.sleep(.02)
        assert dead==['1']*4
        original=(runtime/'tmux.json').read_text()
        wrong={**record,'launch_id':'wrong-identity'}
        (runtime/'tmux.json').write_text(json.dumps(wrong))
        assert not cleanup_tmux(runtime)
        assert has_session('probe',socket)
        (runtime/'tmux.json').write_text(original)
        assert cleanup_tmux(runtime)
        assert not has_session('probe',socket)
    finally:
        subprocess.run([*prefix,'kill-server'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def test_early_process_failure_stays_visible(tmp_path):
    socket='w1196_test_'+uuid.uuid4().hex[:12]
    prefix=tmux_command(socket)
    try:
        start_tmux([('failure','echo terminal-probe-failure; exit 7')],tmp_path,tmp_path,
                   session='failure_probe',socket=socket)
        end=time.monotonic()+5
        while time.monotonic()<end:
            status=subprocess.check_output([*prefix,'list-panes','-t','failure_probe',
                                             '-F','#{pane_dead} #{pane_dead_status}'],text=True).strip()
            if status=='1 7':break
            time.sleep(.02)
        # tmux's exit-status line can scroll the first output line into history.
        captured = subprocess.check_output(
            [*prefix,'capture-pane','-p','-S','-','-t','failure_probe'],text=True)
        assert status=='1 7', captured
        assert 'terminal-probe-failure' in captured
        assert cleanup_tmux(tmp_path)
    finally:
        subprocess.run([*prefix,'kill-server'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
