from __future__ import annotations

import logging
import time
from functools import cached_property

import numpy as np
from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_mycobot280 import MyCobot280Config
from .kinematics import JOINT_NAMES, clip_to_limits

logger = logging.getLogger(__name__)

# pymycobot rejects angles outside its limits; stay a hair inside so rounding never trips it.
_LIMIT_MARGIN_DEG = 0.05


class MyCobot280(Robot):
    """myCobot 280 as a LeRobot robot: joint-angle (deg) position control via pymycobot."""

    config_class = MyCobot280Config
    name = "mycobot280"
    # Position-controlled servos: resending the last targets holds the arm.
    supports_position_hold = True

    def __init__(self, config: MyCobot280Config):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self._arm: _Arm | None = None
        self._last_pos: np.ndarray | None = None
        self._last_gripper = 100.0

    @property
    def _motors_ft(self) -> dict[str, type]:
        ft = {f"{j}.pos": float for j in JOINT_NAMES}
        if self.config.use_gripper:
            ft["gripper.pos"] = float
        return ft

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {key: (cfg.height, cfg.width, 3) for key, cfg in self.config.cameras.items()}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self._arm is not None and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return True  # Joint zeros are set at the factory (or with the M5's own calibration tool).

    def calibrate(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        cfg = self.config
        self._arm = _SimArm(cfg.home_pos) if cfg.mock else _SerialArm(cfg)
        for cam in self.cameras.values():
            cam.connect()
        self.configure()
        if cfg.use_gripper:
            g = self._arm.read_gripper(cfg.gripper_type)
            self._last_gripper = g if np.isfinite(g) else 100.0
        if cfg.go_home_on_connect:
            self._go_home()
        logger.info(f"{self} connected{' (mock)' if cfg.mock else ''}.")

    def configure(self) -> None:
        if self._arm is not None:
            self._arm.configure()

    def _go_home(self) -> None:
        cfg = self.config
        home = clip_to_limits(np.asarray(cfg.home_pos, float), _LIMIT_MARGIN_DEG)
        self._arm.send(home, cfg.home_speed)
        deadline = time.monotonic() + cfg.home_timeout_s
        while True:
            time.sleep(0.2)
            q = self._arm.read(cfg.read_retries)
            self._last_pos = q
            if np.max(np.abs(q - home)) < 2.0:
                return
            if time.monotonic() > deadline:
                logger.warning(
                    f"{self} did not reach home within {cfg.home_timeout_s} s (at {np.round(q, 1)} deg)."
                )
                return

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        q = self._arm.read(self.config.read_retries)
        self._last_pos = q
        obs: RobotObservation = {f"{j}.pos": float(v) for j, v in zip(JOINT_NAMES, q, strict=True)}
        if self.config.use_gripper:
            obs["gripper.pos"] = float(self._arm.read_gripper(self.config.gripper_type))
        for key, cam in self.cameras.items():
            obs[key] = cam.read_latest()
        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Send joint targets (deg). Returns what was sent after the joint-limit / relative-target clipping."""
        cfg = self.config
        q = np.array([float(action[f"{j}.pos"]) for j in JOINT_NAMES])
        if cfg.max_relative_target is not None:
            if self._last_pos is None:
                self._last_pos = self._arm.read(cfg.read_retries)
            step = cfg.max_relative_target
            q = np.clip(q, self._last_pos - step, self._last_pos + step)
        q = clip_to_limits(q, _LIMIT_MARGIN_DEG)
        self._arm.send(q, cfg.speed)
        sent: RobotAction = {f"{j}.pos": float(v) for j, v in zip(JOINT_NAMES, q, strict=True)}
        if cfg.use_gripper:
            # Always return the full applied action, gripper included (LeRobot's position-hold contract).
            if "gripper.pos" in action:
                g = float(np.clip(action["gripper.pos"], 0.0, 100.0))
                if g != self._last_gripper:
                    self._arm.send_gripper(g, cfg.gripper_speed, cfg.gripper_type)
                    self._last_gripper = g
            sent["gripper.pos"] = self._last_gripper
        return sent

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.config.release_on_disconnect:
            self._arm.release()
        self._arm.close()
        self._arm = None
        for cam in self.cameras.values():
            cam.disconnect()
        logger.info(f"{self} disconnected.")


class _Arm:
    def configure(self) -> None: ...
    def read(self, retries: int) -> np.ndarray: ...
    def send(self, q_deg: np.ndarray, speed: int) -> None: ...
    def read_gripper(self, gripper_type: int) -> float: ...
    def send_gripper(self, value: float, speed: int, gripper_type: int) -> None: ...
    def release(self) -> None: ...
    def close(self) -> None: ...


class _SerialArm(_Arm):
    def __init__(self, cfg: MyCobot280Config):
        from pymycobot import MyCobot280 as PyMyCobot280

        self._mc = PyMyCobot280(cfg.port, str(cfg.baudrate))
        self._gap = cfg.min_read_gap_s
        self._last_send = 0.0
        time.sleep(0.1)

    def configure(self) -> None:
        # Fresh mode: run the latest command instead of queueing them.
        self._mc.set_fresh_mode(1)
        time.sleep(0.05)

    def _wait_gap(self) -> None:
        wait = self._gap - (time.monotonic() - self._last_send)
        if wait > 0:
            time.sleep(wait)

    def read(self, retries: int) -> np.ndarray:
        self._wait_gap()
        angles = None
        for _ in range(retries):
            angles = self._mc.get_angles()
            if isinstance(angles, list) and len(angles) == 6:
                return np.asarray(angles, float)
            time.sleep(0.005)
        raise ConnectionError(f"get_angles() failed {retries} times, last reply: {angles!r}")

    def send(self, q_deg: np.ndarray, speed: int) -> None:
        # Without _async, pymycobot waits for a reply the M5 firmware may never send, capping the loop at ~2 Hz.
        self._mc.send_angles([round(float(a), 2) for a in q_deg], int(speed), _async=True)
        self._last_send = time.monotonic()

    def read_gripper(self, gripper_type: int) -> float:
        self._wait_gap()
        value = self._mc.get_gripper_value(gripper_type)
        return float(value) if isinstance(value, (int, float)) and value >= 0 else float("nan")

    def send_gripper(self, value: float, speed: int, gripper_type: int) -> None:
        self._mc.set_gripper_value(int(round(value)), int(speed), gripper_type)
        self._last_send = time.monotonic()

    def release(self) -> None:
        self._mc.release_all_servos()

    def close(self) -> None:
        self._mc.close()


class _SimArm(_Arm):
    """Each joint follows its target at a speed set by send_angles' speed (100 ~ 200 deg/s)."""

    def __init__(self, q0):
        self._q = np.array(q0, float)
        self._target = self._q.copy()
        self._rate = 0.0
        self._t = time.monotonic()
        self._gripper = 100.0

    def _advance(self) -> None:
        now = time.monotonic()
        step = self._rate * (now - self._t)
        self._t = now
        self._q += np.clip(self._target - self._q, -step, step)

    def read(self, retries: int) -> np.ndarray:
        self._advance()
        return self._q.copy()

    def send(self, q_deg: np.ndarray, speed: int) -> None:
        self._advance()
        self._target = np.array(q_deg, float)
        self._rate = 2.0 * speed

    def read_gripper(self, gripper_type: int) -> float:
        return self._gripper

    def send_gripper(self, value: float, speed: int, gripper_type: int) -> None:
        self._gripper = value

    def close(self) -> None:
        pass

    def release(self) -> None:
        pass
