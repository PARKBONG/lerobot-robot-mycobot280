"""myCobot 280 joint limits, forward kinematics and a damped least-squares IK step.

Angles are in degrees, as `pymycobot` and the LeRobot action/observation use
them; they map one-to-one to the URDF joint angles. Body offsets come from the
official myCobot 280 URDF. Positions are in meters in the base frame: origin on
the J1 axis at the top of the base plate, x toward the M5Stack screen side, z up.
"""

from __future__ import annotations

import numpy as np

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

# Same as pymycobot's `MyCobot280` limits (robot_info.py), which reject angles outside them.
JOINT_LIMITS_DEG = np.array(
    [(-168.0, 168.0), (-140.0, 140.0), (-150.0, 150.0), (-150.0, 150.0), (-155.0, 160.0), (-180.0, 180.0)]
)

# Flange pointing straight down, ~15 cm in front of the base and 15 cm up.
HOME_DEG = (0.0, 3.266, -119.347, 24.465, 0.0, 0.0)

# (pos, quat wxyz) of link1..link6 relative to their parent body.
_BODY_OFFSETS = (
    ((0.0, 0.0, 0.13156), (1.0, 0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.499998, 0.500002, 0.5, -0.5)),
    ((-0.1104, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ((-0.096, 0.0, 0.06462), (0.707105, 0.0, 0.0, -0.707108)),
    ((0.0, -0.07318, 0.0), (0.499998, 0.5, -0.5, 0.500002)),
    ((0.0, 0.0456, 0.0), (0.707105, -0.707108, 0.0, 0.0)),
)


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_OFFSETS = tuple((np.array(p, float), _quat_to_mat(q)) for p, q in _BODY_OFFSETS)


def clip_to_limits(q_deg: np.ndarray, margin_deg: float = 0.0) -> np.ndarray:
    return np.clip(q_deg, JOINT_LIMITS_DEG[:, 0] + margin_deg, JOINT_LIMITS_DEG[:, 1] - margin_deg)


def flange_pose(q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flange position (m) and rotation matrix in the base frame."""
    return _forward(q_deg)[:2]


def _forward(q_deg: np.ndarray):
    q = np.radians(np.asarray(q_deg, float))
    pos, rot = np.zeros(3), np.eye(3)
    origins, axes = [], []
    for (p, r), angle in zip(_OFFSETS, q, strict=True):
        pos = pos + rot @ p
        rot = rot @ r
        origins.append(pos)
        axes.append(rot[:, 2])  # Every joint turns about its body's local z axis.
        rot = rot @ _rot_z(angle)
    return pos, rot, np.array(origins), np.array(axes)


def jacobian(q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flange position, rotation and the 6x6 geometric Jacobian (rows: linear m, angular rad; per radian)."""
    pos, rot, origins, axes = _forward(q_deg)
    jac = np.zeros((6, 6))
    for i in range(6):
        jac[:3, i] = np.cross(axes[i], pos - origins[i])
        jac[3:, i] = axes[i]
    return pos, rot, jac


def rotvec(rot: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (log map)."""
    cos = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    if angle < 1e-6:
        return 0.5 * w
    if np.pi - angle < 1e-4:  # Near 180 degrees: axis from the symmetric part.
        axis = np.sqrt(np.clip((np.diag(rot) + 1.0) / 2.0, 0.0, None))
        k = int(np.argmax(axis))
        axis = axis * np.where(rot[k] + rot[:, k] < 0, -1.0, 1.0)
        axis[k] = abs(axis[k])
        return angle * axis / np.linalg.norm(axis)
    return angle * w / (2.0 * np.sin(angle))


def axis_angle_to_mat(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * kx @ kx


def ik_step(
    q_deg: np.ndarray,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    *,
    iterations: int = 3,
    damping: float = 0.01,
    rot_weight: float = 0.1,
    max_step_deg: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Move joint angles toward a flange pose with damped least squares.

    `rot_weight` (m/rad) trades orientation against position error. The total change is
    capped at `max_step_deg` per joint. Returns the new angles (deg, within the joint
    limits) and the remaining position (m) and orientation (rad) errors.
    """
    q0 = np.asarray(q_deg, float)
    q = q0.copy()
    w = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
    for _ in range(iterations):
        pos, rot, jac = jacobian(q)
        err = np.concatenate([target_pos - pos, rotvec(target_rot @ rot.T)]) * w
        jw = jac * w[:, None]
        dq = jw.T @ np.linalg.solve(jw @ jw.T + damping**2 * np.eye(6), err)
        q = q + np.degrees(dq)
        if max_step_deg is not None:
            q = q0 + np.clip(q - q0, -max_step_deg, max_step_deg)
        q = clip_to_limits(q)
    pos, rot = flange_pose(q)
    return q, float(np.linalg.norm(target_pos - pos)), float(np.linalg.norm(rotvec(target_rot @ rot.T)))
