"""Preflight and launch the W1196 ROS 2 stack using its Python 3.10 environment."""
import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys

DEPLOY = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY / 'rl_real_py'))
from rl_real_py.deployment_config import load_settings
from terminal_launch import choose_terminal, check_terminal, node_shell, start_tmux, attach_tmux, SESSION


def run(argv):
    subprocess.run([str(x) for x in argv], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEPLOY / 'rl_real_py/configs/common.yaml')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--terminal', choices=['auto','gui','tmux'], default='auto',
                        help='auto: desktop windows with DISPLAY, otherwise SSH-compatible tmux')
    args = parser.parse_args()
    import os as _hardware_env
    if not args.check_only and (_hardware_env.environ.get("ROBOT_HARDWARE_CONFIGURED") != "1" or not _hardware_env.environ.get("ROS_DOMAIN_ID", "").isdecimal()):
        raise SystemExit("Configure and review the local hardware bindings before enabling physical operation.")
    cfg, walk, root = load_settings(args.config)
    for name in ('rclpy', 'onnxruntime', 'serial'):
        importlib.import_module(name)
    from ament_index_python.packages import get_package_prefix
    for package, workspace in [('rl_real_py', 'rl_real_py'), ('armcontrol', 'control_ws'), ('wit_ros2_imu', 'imu_ws')]:
        prefix = Path(get_package_prefix(package)).resolve()
        expected = (DEPLOY / workspace / 'install').resolve()
        if not prefix.is_relative_to(expected):
            raise ValueError(f'{package} resolves outside this repository: {prefix}; rebuild/source local overlays')
    from rl_real_py.rl_real_common import RL_real
    if getattr(RL_real, 'w1196_contract_version', None) != 3:
        raise ValueError('Rebuild rl_real_py: missing W1196 contract support')
    run([sys.executable, '-c', 'from rl_real_py.rl_real_common import RL_real, main; assert getattr(RL_real, "w1196_contract_version", None) == 3, "Rebuild rl_real_py"; main()', '--ros-args',
         '-p', f'config_file:={args.config.resolve()}', '-p', 'preflight_only:=true'])
    run([sys.executable, DEPLOY / 'sync_pd.py', '--config', args.config, '--check-only'])
    driver = DEPLOY / 'control_ws/install/armcontrol/lib/armcontrol/arm_control_node'
    binary = driver.read_bytes()
    if b'Motor configuration PASS; no ports, publishers or motor enable' not in binary:
        raise ValueError('Rebuild armcontrol: offline preflight marker missing')
    if cfg.get('controller') == 'walk_only' and b'JointFeedback/v1' not in binary:
        raise ValueError('Rebuild armcontrol: driver does not publish the matched joint feedback')
    hardware, topics = cfg['hardware'], cfg['topics']
    backend = hardware['transport']
    if backend == 'SERIAL' and b'SerialRX/async-v1' not in binary:
        raise ValueError('Rebuild armcontrol: installed serial driver lacks independent feedback readers')
    if backend not in ('CAN', 'SERIAL'):
        raise ValueError('hardware.transport must be CAN or SERIAL')
    driver_args = [driver, '--ros-args', '-p', f'expected_transport:={backend}',
                   '-p', f'motor_config_file:={DEPLOY / "control_ws/src/armcontrol/config/motors.yaml"}']
    run([*driver_args, '-p', 'preflight_only:=true'])
    print('[preflight] PASS: policy, shared observations/actions, original actuator contract, PD and compiled driver.', flush=True)
    print('[hardware] MIT sends q_des, dq_des=0, effort_ff=0 and trained Kp/Kd. Firmware torque/speed caps are not verified by this offline check.', flush=True)
    command_space = hardware.get('joint_command_space', 'unconfirmed')
    convention = 'existing 1:1 angle mapping with motors.yaml directions' if command_space == 'model_joint' else 'not configured'
    print(f'[hardware] joint command space: {command_space}; {convention}.', flush=True)
    if args.check_only:
        return
    if backend == 'SERIAL':
        devices = [hardware['left_device'], hardware['right_device'], hardware['imu_port']]
        for side in ('left', 'right'):
            driver_args += ['-p', f'{side}_arm_device:={hardware[side + "_device"]}']
    else:
        devices = [hardware['imu_port']]
        for side in ('left', 'right'):
            interface = hardware[side + '_can']
            if not Path('/sys/class/net', interface).exists():
                raise FileNotFoundError(f'Missing CAN interface: {interface}')
            driver_args += ['-p', f'{side}_arm_can_name:={interface}']
    missing = [p for p in devices if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f'Hardware not connected: {missing}; no nodes or motors started')
    if hardware.get('joint_command_space') != 'model_joint':
        raise ValueError('Select a supported joint command convention. This driver supports model_joint: the existing 1:1 angle mapping with motors.yaml directions.')
    for p in devices:
        if not os.access(p, os.R_OK | os.W_OK):
            raise PermissionError(f'Cannot access device: {p}')
    if subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', r'(^|/)(arm_control_node|rl_real_common)(\s|$)|from rl_real_py.rl_real_common import main'], stdout=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError('A motor driver or RL node is already running')
    terminal = choose_terminal(args.terminal)
    check_terminal(terminal, DEPLOY/'runtime')
    joy = Path('/opt/ros/humble/lib/joy/game_controller_node')
    if not joy.exists():
        raise FileNotFoundError('Install ros-humble-joy')
    run([sys.executable, DEPLOY / 'sync_pd.py', '--config', args.config])
    driver_args += ['-r', f'/left_joint_states:={topics["joint_state"]}',
                    '-r', f'/left_joint_states/feedback:={topics["joint_state"]}/feedback', '-r', f'/dog_joint_pos:={topics["command"]}',
                    '-r', f'/motor_warn:={topics["motor_warn"]}']
    jobs = [('Gamepad', [joy, '--ros-args', '-p', 'autorepeat_rate:=20.0', '-r', f'joy:={topics["gamepad"]}']),
            ('IMU', [sys.executable, '-c', 'from wit_ros2_imu.wit_ros2_imu import main; main()', '--ros-args',
                     '-p', f'port:={hardware["imu_port"]}', '-p', f'baud:={hardware["imu_baud"]}', '-r', f'/imu:={topics["imu"]}']),
            ('W1196 motors', driver_args),
            ('W1196 policy', [sys.executable, '-c', 'from rl_real_py.rl_real_common import main; main()', '--ros-args',
                              '-p', f'config_file:={args.config.resolve()}'])]
    shells = [(title, node_shell(DEPLOY, sys.executable, title, command)) for title, command in jobs]
    if terminal == 'tmux':
        start_tmux(shells, DEPLOY/'runtime', root)
        print(f'[terminal] tmux session {SESSION}; reconnect: tmux attach -t {SESSION}', flush=True)
        print('[terminal] Ctrl+B, then D detaches; it does not stop the robot. Use deploy/stop_real.sh to close the stack.', flush=True)
    else:
        for title, shell in shells:
            run(['gnome-terminal', '--title=' + title, '--', 'bash', '-c', shell])
    print(f'Started: {walk.name} walk-only. Hold current posture; 4/LB+Start slowly returns to ready pose; 1/LB+A walks. 0/Start/B stops the policy and holds the last target; it does not cut motor power.')
    if terminal == 'tmux' and sys.stdin.isatty() and sys.stdout.isatty():
        attach_tmux()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, PermissionError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'[startup blocked] {error}', file=sys.stderr)
        raise SystemExit(1)
