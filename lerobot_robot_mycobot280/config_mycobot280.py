from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig

from .kinematics import HOME_DEG


@RobotConfig.register_subclass("mycobot280")
@dataclass
class MyCobot280Config(RobotConfig):
    """Elephant Robotics myCobot 280 (M5 / Pi / Jetson) over pymycobot.

    Actions and observations are joint angles in degrees (`joint1.pos` .. `joint6.pos`),
    plus `gripper.pos` (0 closed .. 100 open) when `use_gripper` is set.
    """

    # Serial port of the robot, e.g. /dev/ttyUSB0 (M5 over USB), /dev/ttyAMA0 (Pi), COM3 (Windows).
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200
    # send_angles speed, 1..100. Fresh mode is on, so each action replaces the previous one.
    speed: int = 80
    # No hardware: a simulated arm follows the targets. For testing the pipeline.
    mock: bool = False

    # Move to `home_pos` at connect, so the keyboard teleop (which starts from the same pose) is in sync.
    go_home_on_connect: bool = True
    home_pos: tuple[float, ...] = HOME_DEG
    home_speed: int = 30
    home_timeout_s: float = 6.0
    # Release the servos at disconnect (the arm falls!). By default they keep holding.
    release_on_disconnect: bool = False

    # Safety: cap each joint's target to this many degrees from the last measured angle. None = off.
    max_relative_target: float | None = None
    # The M5 can drop a get_angles that comes right after send_angles (pymycobot then waits for its
    # read timeout). Reads wait this long after the last send.
    min_read_gap_s: float = 0.04
    read_retries: int = 5

    use_gripper: bool = False
    # pymycobot gripper type: 1 adaptive, 3 parallel, 4 flexible.
    gripper_type: int = 1
    gripper_speed: int = 50

    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if len(self.home_pos) != 6:
            raise ValueError(f"home_pos needs 6 joint angles, got {self.home_pos}")
        if not 1 <= self.speed <= 100 or not 1 <= self.home_speed <= 100:
            raise ValueError("speed and home_speed must be in 1..100")
