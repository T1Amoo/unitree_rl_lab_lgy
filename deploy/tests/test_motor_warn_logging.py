"""Exercise actual Humble log-site caching without constructing a ROS node."""
import json
from types import SimpleNamespace
from rclpy.logging import get_logger
from rl_real_py.rl_real_common import RL_real


def test_motor_status_severity_changes_do_not_crash_ros_callback():
    logger = get_logger('w1196_motor_warn_regression')
    node = SimpleNamespace(get_logger=lambda: logger)
    for states in (['使能']*6, ['失能']*6, ['过温'], ['使能']*6, ['失能']*6):
        message = SimpleNamespace(data=json.dumps({'errors': [{'err': state} for state in states]}))
        RL_real._on_motor_warn(node, message)
    RL_real._on_motor_warn(node, SimpleNamespace(data='invalid status json'))
