# lerobot_robot_mycobot280

[LeRobot](https://github.com/huggingface/lerobot) plugin for the Elephant Robotics
**myCobot 280** (M5, Pi, Jetson Nano): a `mycobot280` robot and a `mycobot280_keyboard`
teleoperator. LeRobot does not support the myCobot natively; installing this package
registers both types with every `lerobot-*` command (third-party plugin, LeRobot >= 0.7).

- Robot: joint position control through [pymycobot](https://github.com/elephantrobotics/pymycobot).
  Actions and observations are joint angles in degrees, `joint1.pos` .. `joint6.pos`
  (+ `gripper.pos`, 0..100, with `--robot.use_gripper=true`), plus any cameras.
- Keyboard teleop: hold keys to move the flange in Cartesian space (IK, default) or one
  joint at a time. It outputs absolute joint targets, so recorded datasets train
  standard LeRobot policies (ACT, Diffusion, SmolVLA, pi0, ...).
- `--robot.mock=true` runs without hardware.

> [!NOTE]
> Status: tested with the mock robot and LeRobot 0.7 (unit tests, `lerobot-teleoperate`,
> `lerobot-record`). Not yet validated on a real myCobot 280; please open an issue with
> what you find.

## Install

```bash
# Or without cloning: pip install git+https://github.com/PARKBONG/lerobot-robot-mycobot280
git clone https://github.com/PARKBONG/lerobot-robot-mycobot280 && cd lerobot-robot-mycobot280
pip install -e .            # or: uv sync
```

## Use

```bash
# Find the serial port (M5: /dev/ttyUSB0 or /dev/ttyACM0, Pi: /dev/ttyAMA0, Windows: COMx).
lerobot-find-port

# Teleoperate. The robot moves to its home pose first, then follows the keyboard.
lerobot-teleoperate --robot.type=mycobot280 --robot.port=/dev/ttyUSB0 \
  --teleop.type=mycobot280_keyboard --fps=10

# Record a dataset (local only here; drop push_to_hub=false to upload).
lerobot-record --robot.type=mycobot280 --robot.port=/dev/ttyUSB0 \
  --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --teleop.type=mycobot280_keyboard \
  --dataset.repo_id=<user>/mycobot280_pick --dataset.single_task="Pick up the cube" \
  --dataset.fps=10 --dataset.num_episodes=20 --dataset.episode_time_s=30 --dataset.push_to_hub=false

# No robot: everything above works with --robot.mock=true.
```

Run at **10 Hz** (`--fps=10`, `--dataset.fps=10`): one control step is a `send_angles`
plus a `get_angles` over serial, and the M5 cannot keep a much faster loop without
stalled reads.

## Keyboard

| Mode | Keys |
|---|---|
| ee (default) | `w`/`s` +x/-x, `a`/`d` +y/-y, `r`/`f` up/down (base frame); `u`/`o` roll, `i`/`k` pitch, `j`/`l` yaw (about base x/y/z) |
| joint | `1`..`6` joint +, `q` `w` `e` `r` `t` `y` joint - |
| both | `p` toggle mode, `h` back to start pose, `[` / `]` half / double speed, `m` / `n` gripper open / close |

Arrow keys, Esc, Enter, Space, Tab and Backspace are not used, because `lerobot-record`
uses them (right arrow = next episode, left = re-record, Esc = stop).

The base frame has its origin on the J1 axis at the top of the base plate, x toward the
M5Stack screen side, z up. Targets the arm cannot reach stop at the reachable pose
instead of piling up.

Key capture uses pynput, which needs an X11 session on Linux (not Wayland, not SSH
without a display), a Windows desktop, or macOS with Input Monitoring allowed. Without
it the teleop warns and holds its start pose.

## Robot options

| Option | Default | |
|---|---|---|
| `port`, `baudrate` | `/dev/ttyUSB0`, 115200 | Serial connection |
| `speed` | 80 | `send_angles` speed, 1..100 |
| `go_home_on_connect`, `home_pos` | true, flange pointing down | The teleop starts from the same pose (`--teleop.start_pos`); change both together |
| `max_relative_target` | none | Cap each joint target to this many degrees from the last reading |
| `release_on_disconnect` | false | Releasing the servos drops the arm |
| `use_gripper`, `gripper_type` | false, 1 | pymycobot gripper type: 1 adaptive, 3 parallel, 4 flexible |
| `min_read_gap_s` | 0.04 | Wait after a send before reading; the M5 drops reads that come too soon |
| `mock` | false | Simulated arm |

Targets are clipped to pymycobot's MyCobot280 joint limits. The keyboard teleop has no
collision checking: start slowly (`[`) and keep a hand near the power switch.

## Tests

```bash
uv run pytest
```

The forward kinematics come from the official URDF and are checked against
reference poses; the plugin is checked to load through LeRobot's third-party
discovery. No hardware is needed.
