"""Newton-Raphson inverse kinematics for the UR5e arm.

Poses are expressed in the arm's base frame as six values: position (x, y, z)
in metres followed by orientation as exponential coordinates (rotation vector).
The pose solved for is the stylus tip mounted on the flange.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from kinematic_helpers import T01, T12, T23, T34, T45, T56

MAX_ITERS = 10  # Newton-Raphson iterations per call
TOL = 1e-5      # stop when the pose error norm is below this

# Distance from the flange (frame 6) to the stylus tip's contact point.
# Frame 6's z-axis points back into the wrist, so the tip lies along -z6.
# Must match the STYLUS in worlds/sojourner.wbt (shaft 0.08 + tip radius 0.01).
TOOL_LENGTH = 0.09
T6_TIP = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, -TOOL_LENGTH],
    [0.0, 0.0, 0.0, 1.0],
])


def forward_kinematics(q):
    """Return the frames [T00, T01, ..., T06, T0tip] for joint angles q."""
    transforms = [T01, T12, T23, T34, T45, T56]
    frames = [np.eye(4)]
    for i, T in enumerate(transforms):
        frames.append(frames[-1] @ T(q[i]))
    frames.append(frames[6] @ T6_TIP)
    return frames


def compute_jacobian(frames):
    """Geometric (space) Jacobian of the stylus tip, 6x6.

    Rows 0-2 are linear velocity, rows 3-5 angular velocity. Joint i rotates
    about the z-axis of frame i, starting with the base frame (identity).
    """
    J = np.zeros((6, 6))
    p_e = frames[-1][:3, 3]
    for i in range(6):
        z = frames[i][:3, 2]
        p = frames[i][:3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


def pose_error(frames, desired_pose):
    """6-vector error: position difference, then orientation error as a rotation vector."""
    p_e = frames[-1][:3, 3]
    R_e = frames[-1][:3, :3]

    p_d = np.array(desired_pose[:3])
    R_d = R.from_rotvec(desired_pose[3:]).as_matrix()

    e_p = p_d - p_e
    e_w = R.from_matrix(R_d @ R_e.T).as_rotvec()
    return np.concatenate([e_p, e_w])


def solve_ik(desired_pose, current_q):
    """Return six joint angles (radians) that put the stylus tip at desired_pose.

    desired_pose: [x, y, z, rx, ry, rz] in the arm's base frame.
    current_q: joint angles to start the search from (seed), usually the
    last commanded angles. The seed must not be singular (e.g. all zeros).
    """
    q = np.array(current_q, dtype=float)

    for _ in range(MAX_ITERS):
        frames = forward_kinematics(q)
        e = pose_error(frames, desired_pose)
        if np.linalg.norm(e) < TOL:
            break

        J = compute_jacobian(frames)
        dq = np.linalg.solve(J, e)
        q = q + dq

    return q.tolist()
