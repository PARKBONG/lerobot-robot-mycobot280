from __future__ import annotations

from dataclasses import dataclass

from lerobot.teleoperators import TeleoperatorConfig

from .kinematics import HOME_DEG


@TeleoperatorConfig.register_subclass("mycobot280_keyboard")
@dataclass
class MyCobot280KeyboardConfig(TeleoperatorConfig):
    """Keyboard teleop for the `mycobot280` robot. Outputs absolute joint targets (deg).

    Hold keys to move. `ee` mode moves the flange in the base frame (IK), `joint` mode
    moves one joint per key pair. See the package README for the key map.
    """

    # "ee" (Cartesian) or "joint". `p` toggles while running.
    mode: str = "ee"
    # Must be where the robot is when teleop starts: the robot's `home_pos` (it goes there at connect).
    start_pos: tuple[float, ...] = HOME_DEG
    linear_speed: float = 0.05  # m/s
    angular_speed: float = 30.0  # deg/s
    joint_speed: float = 30.0  # deg/s, joint mode and the `h` (back to start) move
    # Per-joint speed cap of the IK output, deg/s. Keeps the arm slow near singularities.
    max_joint_speed: float = 90.0
    use_gripper: bool = False
    gripper_speed: float = 50.0  # gripper units (0..100) per second

    def __post_init__(self):
        if self.mode not in ("ee", "joint"):
            raise ValueError(f"mode must be 'ee' or 'joint', got {self.mode!r}")
        if len(self.start_pos) != 6:
            raise ValueError(f"start_pos needs 6 joint angles, got {self.start_pos}")
