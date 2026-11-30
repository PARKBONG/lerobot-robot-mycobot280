"""LeRobot plugin for the Elephant Robotics myCobot 280: robot `mycobot280`, teleop `mycobot280_keyboard`.

LeRobot imports this package on startup (its name starts with `lerobot_robot_`), which
registers both types:

  lerobot-teleoperate --robot.type=mycobot280 --robot.port=/dev/ttyUSB0 --teleop.type=mycobot280_keyboard
"""

from .config_mycobot280 import MyCobot280Config
from .config_mycobot280_keyboard import MyCobot280KeyboardConfig
from .mycobot280 import MyCobot280
from .mycobot280_keyboard import MyCobot280Keyboard

__all__ = ["MyCobot280", "MyCobot280Config", "MyCobot280Keyboard", "MyCobot280KeyboardConfig"]
__version__ = "0.1.0"
