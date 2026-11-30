"""Keyboard teleop for the myCobot 280: hold keys to move the flange (IK) or single joints.

Arrow keys, Esc, Enter, Space, Tab and Backspace are left free for `lerobot-record`'s
own controls (right = next episode, left = re-record, Esc = stop).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators import Teleoperator
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_mycobot280_keyboard import MyCobot280KeyboardConfig
from .kinematics import JOINT_NAMES, axis_angle_to_mat, clip_to_limits, flange_pose, ik_step

logger = logging.getLogger(__name__)

# key -> (axis, sign). Translation along base x/y/z, rotation about base x/y/z.
EE_KEYS = {
    "w": ("x", 1),
    "s": ("x", -1),
    "a": ("y", 1),
    "d": ("y", -1),
    "r": ("z", 1),
    "f": ("z", -1),
    "u": ("rx", 1),
    "o": ("rx", -1),
    "i": ("ry", 1),
    "k": ("ry", -1),
    "j": ("rz", 1),
    "l": ("rz", -1),
}
# Joint mode: number row = +, the letter below it = -.
JOINT_KEYS = {
    **{str(i + 1): (i, 1) for i in range(6)},
    **{c: (i, -1) for i, c in enumerate("qwerty")},
}
GRIPPER_KEYS = {"m": 1, "n": -1}  # m opens, n closes.
_AXES = ("x", "y", "z", "rx", "ry", "rz")
# Above this IK residual the target is out of reach: it snaps back to the reached pose (no wind-up).
_MAX_POS_ERR = 0.005
_MAX_ROT_ERR = np.radians(3.0)
_MAX_DT = 0.2

HELP = """\
myCobot 280 keyboard teleop (hold keys; arrow keys / Esc stay with lerobot-record)
  ee mode:    w/s +x/-x   a/d +y/-y   r/f up/down     (base frame)
              u/o roll    i/k pitch   j/l yaw         (about base x/y/z)
  joint mode: 1..6 joint +   q w e r t y joint -
  p toggle ee/joint   h back to start pose   [ / ] slower/faster   m/n gripper open/close"""


class KeyboardController:
    """Turns the set of held keys into joint targets. Pure logic, no keyboard access."""

    def __init__(self, cfg: MyCobot280KeyboardConfig):
        self.cfg = cfg
        self.mode = cfg.mode
        self.start = clip_to_limits(np.asarray(cfg.start_pos, float))
        self.q = self.start.copy()
        self.gripper = 100.0
        self.scale = 1.0
        self.homing = False
        self._target_pos, self._target_rot = flange_pose(self.q)

    def press(self, key: str) -> None:
        """One-shot keys, on key down."""
        if key == "p":
            self.mode = "joint" if self.mode == "ee" else "ee"
            self._sync_target()
            logger.info(f"teleop mode: {self.mode}")
        elif key == "h":
            self.homing = True
        elif key == "[":
            self.scale = max(0.125, self.scale / 2)
            logger.info(f"teleop speed x{self.scale:g}")
        elif key == "]":
            self.scale = min(4.0, self.scale * 2)
            logger.info(f"teleop speed x{self.scale:g}")

    def _sync_target(self) -> None:
        self._target_pos, self._target_rot = flange_pose(self.q)

    def step(self, held: set[str], dt: float) -> np.ndarray:
        cfg = self.cfg
        dt = min(max(dt, 0.0), _MAX_DT)
        if self.homing:
            move = cfg.joint_speed * self.scale * dt
            self.q = self.q + np.clip(self.start - self.q, -move, move)
            self._sync_target()
            if np.allclose(self.q, self.start, atol=1e-6):
                self.homing = False
        elif self.mode == "joint":
            dq = np.zeros(6)
            for key in held:
                if key in JOINT_KEYS:
                    i, sign = JOINT_KEYS[key]
                    dq[i] += sign
            if dq.any():
                self.q = clip_to_limits(self.q + dq * cfg.joint_speed * self.scale * dt)
                self._sync_target()
        else:
            twist = dict.fromkeys(_AXES, 0.0)
            for key in held:
                if key in EE_KEYS:
                    axis, sign = EE_KEYS[key]
                    twist[axis] += sign
            if any(twist.values()):
                lin = np.array([twist["x"], twist["y"], twist["z"]]) * cfg.linear_speed * self.scale * dt
                ang = (
                    np.array([twist["rx"], twist["ry"], twist["rz"]])
                    * np.radians(cfg.angular_speed)
                    * self.scale
                    * dt
                )
                self._target_pos = self._target_pos + lin
                self._target_rot = axis_angle_to_mat(ang) @ self._target_rot
                self.q, pos_err, rot_err = ik_step(
                    self.q, self._target_pos, self._target_rot, max_step_deg=cfg.max_joint_speed * dt
                )
                if pos_err > _MAX_POS_ERR or rot_err > _MAX_ROT_ERR:
                    self._sync_target()
            # No key held: the target stays exactly where it is.
        for key, sign in GRIPPER_KEYS.items():
            if key in held:
                self.gripper = float(np.clip(self.gripper + sign * cfg.gripper_speed * dt, 0.0, 100.0))
        return self.q.copy()


class MyCobot280Keyboard(Teleoperator):
    config_class = MyCobot280KeyboardConfig
    name = "mycobot280_keyboard"

    def __init__(self, config: MyCobot280KeyboardConfig):
        super().__init__(config)
        self.config = config
        self.controller = KeyboardController(config)
        self._held: set[str] = set()
        self._pressed: list[str] = []
        self._lock = threading.Lock()
        self._listener = None
        self._connected = False
        self._last_t: float | None = None

    @property
    def action_features(self) -> dict:
        ft = {f"{j}.pos": float for j in JOINT_NAMES}
        if self.config.use_gripper:
            ft["gripper.pos"] = float
        return ft

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        try:
            from lerobot.utils.keyboard_input import pynput_can_capture
            from pynput import keyboard

            if not pynput_can_capture():
                raise RuntimeError("no X11 / Windows / macOS desktop session")
            self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            self._listener.start()
            print(HELP)
        except Exception as e:  # Headless, Wayland, or pynput missing: hold the start pose.
            logger.warning(
                f"Keyboard capture unavailable ({e}). The teleop will hold its start pose. pynput needs an "
                "X11 session on Linux, a Windows desktop, or macOS with Input Monitoring allowed."
            )
            self._listener = None
        self._connected = True

    @staticmethod
    def _key_name(key) -> str | None:
        char = getattr(key, "char", None)
        return char.lower() if isinstance(char, str) else None

    def _on_press(self, key) -> None:
        name = self._key_name(key)
        if name is not None:
            with self._lock:
                if name not in self._held:
                    self._pressed.append(name)
                self._held.add(name)

    def _on_release(self, key) -> None:
        name = self._key_name(key)
        if name is not None:
            with self._lock:
                self._held.discard(name)

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        now = time.monotonic()
        dt = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        with self._lock:
            held, pressed = set(self._held), self._pressed
            self._pressed = []
        for key in pressed:
            self.controller.press(key)
        q = self.controller.step(held, dt)
        action: RobotAction = {f"{j}.pos": float(v) for j, v in zip(JOINT_NAMES, q, strict=True)}
        if self.config.use_gripper:
            action["gripper.pos"] = self.controller.gripper
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    @check_if_not_connected
    def disconnect(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._connected = False
