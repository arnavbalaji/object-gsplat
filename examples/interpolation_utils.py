#!/usr/bin/env python3
"""
Utility functions for COLMAP pose interpolation (cam2world space).
"""

from typing import List

import numpy as np


def get_frame_id_from_name(name: str) -> int:
    """
    Get integer frame id from a filename of the form '000036.png'.

    Assumes:
      - name is '<6-digit integer>.png'
      - zero-padded with zfill(6), e.g. '000036.png'
    """
    # Remove extension, e.g. '000036'
    try:
        stem = name.rsplit(".", 1)[0]
        if not (stem.isdigit() and len(stem) == 6):
            raise ValueError(f"Unexpected image name format (expected 6-digit integer): {name}")
        return int(stem)
    except:
        # "frame_0000001632.jpg" format
        parts = name.rsplit(".", 1)[0].split("_")
        for part in parts:
            if part.isdigit():
                return int(part)
        raise ValueError(f"Unexpected image name format (expected integer in name): {name}")

def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion [w, x, y, z]."""
    m00, m11, m22 = R[0, 0], R[1, 1], R[2, 2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif m11 > m22:
        s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] -> 3x3 rotation matrix."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q

    R = np.array(
        [
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w),     2 * (x * z + y * w)],
            [2 * (x * y + z * w),   1 - 2 * (x**2 + z**2),   2 * (y * z - x * w)],
            [2 * (x * z - y * w),   2 * (y * z + x * w),     1 - 2 * (x**2 + y**2)],
        ],
        dtype=np.float64,
    )
    return R


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between q0 and q1 at t in [0, 1]."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)

    dot = float(np.dot(q0, q1))

    # Take shortest path
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    # If very close, fall back to linear interpolation
    if dot > 0.9995:
        q = (1.0 - t) * q0 + t * q1
        return q / np.linalg.norm(q)

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)

    theta = theta_0 * t
    sin_theta = np.sin(theta)

    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = sin_theta / sin_theta_0

    q = s0 * q0 + s1 * q1
    return q / np.linalg.norm(q)


def interpolate_cam2world(
    T0: np.ndarray, T1: np.ndarray, num_intermediate: int
) -> List[np.ndarray]:
    """
    Interpolate cam2world between T0 and T1.

    - Rotations: SLERP in quaternion space
    - Translations: linear in world space

    Args:
        T0, T1: 4x4 cam2world transforms (in the same world frame)
        num_intermediate: number of poses strictly between T0 and T1

    Returns:
        List of length num_intermediate with 4x4 cam2world transforms.
    """
    R0, t0 = T0[:3, :3], T0[:3, 3]
    R1, t1 = T1[:3, :3], T1[:3, 3]

    q0 = rotmat_to_quat(R0)
    q1 = rotmat_to_quat(R1)

    outs: List[np.ndarray] = []
    for i in range(1, num_intermediate + 1):
        a = i / float(num_intermediate + 1)
        qi = slerp(q0, q1, a)
        Ri = quat_to_rotmat(qi)
        ti = (1.0 - a) * t0 + a * t1

        Ti = np.eye(4, dtype=np.float64)
        Ti[:3, :3] = Ri
        Ti[:3, 3] = ti
        outs.append(Ti)

    return outs
