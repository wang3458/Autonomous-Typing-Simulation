"""ur5e_controller: IK controller for the UR5e mounted on the Sojourner rover.

Presses the W key on the keyboard: from the rest pose, move the stylus to a
point just in front of the key, push in, hold, pull back out, and return to
rest. The key's position comes from
the KEYBOARD node's pose (this robot is a supervisor) plus the W key's fixed
offset on the keyboard, so the target follows the rover if it shifts.
"""

from controller import Supervisor
from inverse_kinematics import solve_ik, forward_kinematics, pose_error
from scipy.spatial.transform import Rotation as R
import numpy as np
import cv2

# W key-cap top centre in the KEYBOARD node's frame (metres), measured from
# the front camera's depth image, and the keyboard face's outward normal in
# the same frame (the keys face the rover along the keyboard's +z).
KEY_W_IN_KEYBOARD = np.array([0.1324, -0.0274, 0.1538])
KEY_NORMAL_IN_KEYBOARD = np.array([0.0, 0.0, 1.0])

APPROACH_DISTANCE = 0.05  # stand-off in front of the key before pressing (m)
PRESS_DEPTH = 0.004       # how far past the key-cap surface to push (m)

# (phase name, duration in seconds); durations are how long the motion takes
PHASES = [
    ("approach", 3.0),  # rest -> in front of the key, turning the stylus to face it
    ("press", 1.0),     # straight in along the key normal
    ("hold", 0.5),      # stay pressed
    ("release", 1.0),   # straight back out
    ("return", 3.0),    # back to the rest pose
    ("done", None),     # stay at rest
]

# Rest pose: arm raised and pulled back toward the rover with the stylus
# pointing at the keyboard (tip about 0.35 m forward and 0.45 m up from the
# base), so it approaches the keys from the front and stays out of the front
# camera's view. The world spawns the arm in this pose (hidden joint fields of
# the Sojourner node). It is also clear of the all-zero singular pose, which
# the IK cannot start from.
REST_Q = [-0.021, -2.013, 2.537, -3.666, -1.55, 1.571]
REST_TOL = 0.01      # rad
IK_WARN_TOL = 1e-3   # warn when the IK pose error is above this

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

marker = robot.getFromDef("ROBOTCOMMAND")
keyboard = robot.getFromDef("KEYBOARD")
if marker is None or keyboard is None:
    print("Could not find DEF ROBOTCOMMAND and DEF KEYBOARD in the world")
    exit(1)
marker_translation_field = marker.getField("translation")

# The arm's own node: its world pose moves with the rover.
arm_node = robot.getSelf()

motors = [robot.getDevice(name) for name in (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")]

sensors = []
for m in motors:
    ps = m.getPositionSensor()
    ps.enable(timestep)
    sensors.append(ps)

# Touch sensor on the stylus tip: 1.0 while the tip is pressing something
fingertip = robot.getDevice("fingertip")
fingertip.enable(timestep)

# Camera on top of the flange, looking along the stylus
wrist_camera = robot.getDevice("wrist_camera")
wrist_camera.enable(timestep)


def show_wrist_camera():
    image = wrist_camera.getImage()
    if image is None:
        return
    frame = np.frombuffer(image, np.uint8).reshape(
        (wrist_camera.getHeight(), wrist_camera.getWidth(), 4))
    cv2.imshow("Wrist Camera", frame)
    cv2.waitKey(1)


def node_pose(node):
    """World rotation matrix and position of a node."""
    return np.array(node.getOrientation()).reshape(3, 3), np.array(node.getPosition())


def key_in_base():
    """W key position and keyboard face normal, in the arm's base frame."""
    R_base, p_base = node_pose(arm_node)
    R_kb, p_kb = node_pose(keyboard)
    p_world = R_kb @ KEY_W_IN_KEYBOARD + p_kb
    position = R_base.T @ (p_world - p_base)
    normal = R_base.T @ R_kb @ KEY_NORMAL_IN_KEYBOARD
    return position, normal / np.linalg.norm(normal)


def facing_rotation(normal):
    """Stylus orientation pointing into the key face.

    The tip lies along the tool's -z, so tool z = the face's outward normal.
    Tool x is kept as close to the base's up direction as possible.
    """
    z = normal
    up = np.array([0.0, 0.0, 1.0])
    x = up - np.dot(up, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return R.from_matrix(np.column_stack([x, y, z]))


# Stylus tip pose at rest, in the base frame
_rest_tip = forward_kinematics(REST_Q)[-1]
REST_TIP_POS = _rest_tip[:3, 3]
REST_TIP_ROT = R.from_matrix(_rest_tip[:3, :3])


def phase_goal(name, key_pos, normal):
    """Stylus tip goal (position, rotation) for a phase, in the base frame."""
    if name in ("return", "done"):
        return REST_TIP_POS, REST_TIP_ROT
    facing = facing_rotation(normal)
    if name in ("press", "hold"):
        return key_pos - PRESS_DEPTH * normal, facing
    return key_pos + APPROACH_DISTANCE * normal, facing


def visualizeCommand(pose):
    # pose is in the arm's base frame; place the marker in the world frame
    R_base, p_base = node_pose(arm_node)
    p_world = R_base @ np.array(pose[:3]) + p_base
    marker_translation_field.setSFVec3f(p_world.tolist())


# Drive to the rest pose before starting IK
for j, motor in enumerate(motors):
    motor.setPosition(REST_Q[j])

rest_steps = 0
while robot.step(timestep) != -1:
    rest_steps += 1
    show_wrist_camera()
    q_now = [s.getValue() for s in sensors]
    if max(abs(a - b) for a, b in zip(q_now, REST_Q)) < REST_TOL:
        print(f"Arm at rest after {rest_steps} steps")
        break
    if rest_steps * dt > 5.0:
        print("Warning: arm did not reach rest within 5 s; starting IK anyway")
        break

last_q = [s.getValue() for s in sensors]
tip = forward_kinematics(last_q)[-1]
start_pos = tip[:3, 3]
start_rot = R.from_matrix(tip[:3, :3])

phase_index = 0
phase_time = 0.0
was_touching = False
ik_warned = False
print(f"Phase: {PHASES[0][0]}")

# Main loop: the goal is recomputed every step, so it follows the keyboard
# relative to the arm; each phase blends from where the previous one ended.
while robot.step(timestep) != -1:
    name, duration = PHASES[phase_index]
    key_pos, normal = key_in_base()
    goal_pos, goal_rot = phase_goal(name, key_pos, normal)

    if duration is None:
        alpha = 1.0
    else:
        phase_time += dt
        s = min(phase_time / duration, 1.0)
        alpha = s * s * (3.0 - 2.0 * s)  # smoothstep: start and stop gently

    position = start_pos + (goal_pos - start_pos) * alpha
    rotation = R.from_rotvec(
        (goal_rot * start_rot.inv()).as_rotvec() * alpha) * start_rot
    desired_pose = position.tolist() + rotation.as_rotvec().tolist()

    last_q = solve_ik(desired_pose, last_q)
    error = np.linalg.norm(pose_error(forward_kinematics(last_q), desired_pose))
    if error > IK_WARN_TOL and not ik_warned:
        print(f"Warning: IK did not converge in phase '{name}' (error {error:.2e})")
        ik_warned = True

    visualizeCommand(desired_pose)
    for j, motor in enumerate(motors):
        motor.setPosition(last_q[j])

    show_wrist_camera()

    touching = fingertip.getValue() > 0.5
    if touching != was_touching:
        print("Fingertip contact" if touching else "Fingertip released")
        was_touching = touching

    if duration is not None and phase_time >= duration:
        start_pos, start_rot = goal_pos, goal_rot
        phase_index += 1
        phase_time = 0.0
        print(f"Phase: {PHASES[phase_index][0]}")
