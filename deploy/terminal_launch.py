"""Interactive ROS terminals for a desktop or an SSH session; no robot I/O."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import uuid

SESSION = 'w1196_biped'


def choose_terminal(requested, environ=None):
    env = os.environ if environ is None else environ
    if requested == 'auto':
        return 'gui' if env.get('DISPLAY') else 'tmux'
    if requested == 'gui' and not env.get('DISPLAY'):
        raise RuntimeError('DISPLAY is empty; use --terminal tmux from SSH')
    return requested


def tmux_command(socket=None):
    return ['tmux', '-L', socket] if socket else ['tmux']


def has_session(session=SESSION, socket=None):
    return subprocess.run([*tmux_command(socket), 'has-session', '-t', session],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def cleanup_tmux(runtime):
    """Remove only our recorded session, and only after every pane has exited."""
    path = Path(runtime)/'tmux.json'
    if not path.exists() or not shutil.which('tmux'):
        return False
    record = json.loads(path.read_text())
    if record['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        return False
    prefix = tmux_command(record.get('socket'))
    option = subprocess.run([*prefix, 'show-options', '-qv', '-t', record['session'],
                             '@w1196_launch_id'], capture_output=True, text=True)
    if option.returncode or option.stdout.strip() != record['launch_id']:
        return False
    panes = subprocess.run([*prefix, 'list-panes', '-s', '-t', record['session'],
                            '-F', '#{pane_dead}'], capture_output=True, text=True)
    if panes.returncode or not panes.stdout.strip() or any(x != '1' for x in panes.stdout.splitlines()):
        return False
    subprocess.run([*prefix, 'kill-session', '-t', record['session']], check=True)
    return True


def check_terminal(mode, runtime, session=SESSION):
    executable = 'tmux' if mode == 'tmux' else 'gnome-terminal'
    if not shutil.which(executable):
        raise FileNotFoundError(f'{executable} is required for {mode} terminal mode')
    if mode == 'tmux':
        cleanup_tmux(runtime)
        if has_session(session):
            raise RuntimeError(f'Existing session: tmux attach -t {session}; do not start duplicate nodes')


def node_shell(deploy, python, title, command, runtime_name='runtime'):
    # A pre-existing tmux server may hold an old ROS environment. Load this repo.
    if runtime_name not in ('runtime','pace_runtime'):
        raise ValueError('Unknown runtime directory')
    parts = ['set -e', 'unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH',
             'export W1196_RUNTIME_NAME='+runtime_name,
             'export ROS_LOCALHOST_ONLY=1',
             'export ROS_DOMAIN_ID=' + shlex.quote(os.environ.get('ROS_DOMAIN_ID', '0')),
             'export PYTHONUNBUFFERED=1', 'source /opt/ros/humble/setup.bash']
    parts += ['source ' + shlex.quote(str(deploy/ws/'install/setup.bash'))
              for ws in ('imu_ws','control_ws','rl_real_py')]
    mapping = deploy / 'gamecontrollerdb.txt'
    if title == 'Gamepad' and mapping.is_file():
        lines = [line.strip() for line in mapping.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]
        parts += ['export SDL_GAMECONTROLLERCONFIG=' + shlex.quote('\n'.join(lines))]
    parts += ['exec ' + shlex.join([str(python), str(deploy/'run_node.py'), title,
                                  *[str(x) for x in command]])]
    return '; '.join(parts)


def start_tmux(jobs, runtime, cwd, session=SESSION, socket=None):
    """jobs are (window title, bash body). Every job receives its own PTY."""
    if has_session(session, socket):
        raise RuntimeError(f'tmux session already exists: {session}')
    prefix = tmux_command(socket)
    runtime = Path(runtime); runtime.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    record = {'session': session, 'socket': socket, 'launch_id': token,
              'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    window_ids = []
    for index, (title, shell) in enumerate(jobs):
        # Set the pane option from inside its shell, before executing the node.
        # Killing a placeholder via respawn-window races its exit notification.
        bootstrap = (shlex.join([*prefix, 'set-window-option', '-t']) +
                     ' "$TMUX_PANE" remain-on-exit on && exec ' +
                     shlex.join(['bash', '-c', shell]))
        command = shlex.join(['bash', '-c', bootstrap])
        if index == 0:
            argv = [*prefix,'new-session','-d','-P','-F','#{window_id}',
                    '-s',session,'-n',title,'-c',str(cwd),command]
        else:
            argv = [*prefix,'new-window','-d','-P','-F','#{window_id}',
                    '-t',session,'-n',title,'-c',str(cwd),command]
        result = subprocess.run(argv, check=True, capture_output=True, text=True)
        window = result.stdout.strip(); window_ids.append(window)
        if index == 0:
            subprocess.run([*prefix,'set-option','-t',session,'@w1196_launch_id',token],check=True)
            temporary = runtime/'tmux.tmp'
            temporary.write_text(json.dumps(record,indent=2)+'\n')
            temporary.replace(runtime/'tmux.json')
    subprocess.run([*prefix,'select-window','-t',window_ids[-1]],check=True)
    return record


def attach_tmux(session=SESSION):
    action = 'switch-client' if os.environ.get('TMUX') else 'attach-session'
    subprocess.run(['tmux',action,'-t',session],check=True)
