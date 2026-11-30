import numpy as np
import pytest

from lerobot_robot_mycobot280 import (
    MyCobot280,
    MyCobot280Config,
    MyCobot280Keyboard,
    MyCobot280KeyboardConfig,
)
from lerobot_robot_mycobot280.kinematics import (
    HOME_DEG,
    JOINT_LIMITS_DEG,
    axis_angle_to_mat,
    flange_pose,
    ik_step,
    jacobian,
    rotvec,
)
from lerobot_robot_mycobot280.mycobot280_keyboard import KeyboardController

# Flange positions from MuJoCo with the official URDF.
FK_REFERENCE = [
    ([0, 0, 0, 0, 0, 0], [0.0456, -0.064621, 0.41114]),
    ([0.0, 3.266, -119.347, 24.465, 0.0, 0.0], [0.1518, -0.064621, 0.151929]),
    ([17.189, -28.648, 45.837, -11.459, 22.918, 57.296], [0.070256, -0.027322, 0.397165]),
]


@pytest.mark.parametrize(("q", "pos"), FK_REFERENCE)
def test_fk_matches_core(q, pos):
    np.testing.assert_allclose(flange_pose(np.array(q, float))[0], pos, atol=2e-5)


def test_jacobian_matches_finite_difference():
    q = np.array([10.0, -20.0, 30.0, -15.0, 25.0, 40.0])
    pos, rot, jac = jacobian(q)
    eps = 1e-4
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = np.degrees(eps)
        p2, r2 = flange_pose(q + dq)
        np.testing.assert_allclose((p2 - pos) / eps, jac[:3, i], atol=1e-4)
        np.testing.assert_allclose(rotvec(r2 @ rot.T) / eps, jac[3:, i], atol=1e-4)


def test_rotvec_roundtrip():
    rng = np.random.default_rng(0)
    for v in rng.normal(size=(20, 3)):
        v = v / np.linalg.norm(v) * rng.uniform(0, np.pi - 1e-3)
        np.testing.assert_allclose(rotvec(axis_angle_to_mat(v)), v, atol=1e-6)


def test_ik_reaches_nearby_pose():
    q0 = np.array(HOME_DEG)
    pos, rot = flange_pose(q0)
    target = pos + np.array([0.02, -0.03, 0.02])
    q = q0
    for _ in range(10):
        q, pos_err, rot_err = ik_step(q, target, rot)
    assert pos_err < 1e-4 and rot_err < 1e-3
    assert np.all(q >= JOINT_LIMITS_DEG[:, 0]) and np.all(q <= JOINT_LIMITS_DEG[:, 1])


def test_controller_ee_moves_in_straight_line():
    ctl = KeyboardController(MyCobot280KeyboardConfig(linear_speed=0.05))
    p0, r0 = flange_pose(ctl.q)
    for _ in range(10):  # 1 s of +x at 10 Hz.
        q = ctl.step({"w"}, 0.1)
    p, r = flange_pose(q)
    np.testing.assert_allclose(p - p0, [0.05, 0, 0], atol=1e-3)
    assert np.linalg.norm(rotvec(r @ r0.T)) < np.radians(0.5)
    # Released: holds still.
    np.testing.assert_allclose(ctl.step(set(), 0.1), q, atol=1e-6)


def test_controller_unreachable_target_does_not_wind_up():
    ctl = KeyboardController(MyCobot280KeyboardConfig(linear_speed=0.2))
    for _ in range(50):  # Pull far up, beyond reach.
        ctl.step({"r"}, 0.1)
    q_top = ctl.q.copy()
    q = ctl.step({"f"}, 0.1)  # One step down moves down right away.
    assert flange_pose(q)[0][2] < flange_pose(q_top)[0][2]


def test_controller_joint_mode_home_and_speed():
    ctl = KeyboardController(MyCobot280KeyboardConfig(mode="joint", joint_speed=30.0))
    start = ctl.q.copy()
    ctl.step({"1"}, 0.1)
    ctl.step({"q", "2"}, 0.1)  # J1 back, J2 forward.
    np.testing.assert_allclose(ctl.q - start, [0, 3, 0, 0, 0, 0], atol=1e-9)
    ctl.press("]")
    ctl.step({"6"}, 0.1)
    assert ctl.q[5] - start[5] == pytest.approx(6.0)
    ctl.press("h")
    for _ in range(20):
        ctl.step(set(), 0.1)
    np.testing.assert_allclose(ctl.q, start, atol=1e-9)
    ctl.press("p")
    assert ctl.mode == "ee"


def test_mock_robot_roundtrip():
    robot = MyCobot280(MyCobot280Config(mock=True, home_timeout_s=3.0, max_relative_target=20.0))
    robot.connect()
    obs = robot.get_observation()
    assert set(obs) == set(robot.observation_features)
    np.testing.assert_allclose([obs[f"joint{i + 1}.pos"] for i in range(6)], HOME_DEG, atol=2.0)
    sent = robot.send_action({f"joint{i + 1}.pos": 500.0 for i in range(6)})
    assert set(sent) == set(robot.action_features)
    for i in range(6):  # Capped by max_relative_target, then by the joint limits.
        v = sent[f"joint{i + 1}.pos"]
        assert v <= JOINT_LIMITS_DEG[i, 1] and v <= obs[f"joint{i + 1}.pos"] + 20.0 + 1e-9
    robot.disconnect()
    assert not robot.is_connected


def test_mock_robot_returns_full_action_with_gripper():
    robot = MyCobot280(MyCobot280Config(mock=True, go_home_on_connect=False, use_gripper=True))
    robot.connect()
    joints = {f"joint{i + 1}.pos": 0.0 for i in range(6)}
    assert robot.send_action({**joints, "gripper.pos": 30.0})["gripper.pos"] == 30.0
    # An action without the gripper still returns the retained gripper target.
    sent = robot.send_action(joints)
    assert set(sent) == set(robot.action_features) and sent["gripper.pos"] == 30.0
    robot.disconnect()


def test_teleop_headless_holds_start_pose():
    teleop = MyCobot280Keyboard(MyCobot280KeyboardConfig(use_gripper=True))
    teleop.connect()
    action = teleop.get_action()
    assert set(action) == set(teleop.action_features)
    np.testing.assert_allclose([action[f"joint{i + 1}.pos"] for i in range(6)], HOME_DEG, atol=1e-6)

    # Simulated key events go through the same path as pynput's.
    class Key:
        def __init__(self, char):
            self.char = char

    teleop._on_press(Key("N"))
    teleop.get_action()
    teleop._on_release(Key("n"))
    assert teleop.get_action()["gripper.pos"] <= 100.0
    teleop.disconnect()


def test_lerobot_discovers_plugin():
    from lerobot.robots import RobotConfig
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators import TeleoperatorConfig
    from lerobot.teleoperators.utils import make_teleoperator_from_config
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    robot_cfg = RobotConfig.get_choice_class("mycobot280")(mock=True)
    teleop_cfg = TeleoperatorConfig.get_choice_class("mycobot280_keyboard")()
    assert isinstance(make_robot_from_config(robot_cfg), MyCobot280)
    assert isinstance(make_teleoperator_from_config(teleop_cfg), MyCobot280Keyboard)
