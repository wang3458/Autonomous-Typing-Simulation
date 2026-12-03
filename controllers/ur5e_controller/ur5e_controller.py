"""ur5e_controller: IK controller for the UR5e mounted on the Sojourner rover."""

from controller import Robot
from controller import Supervisor
from inverse_kinematics import solve_ik
import numpy as np

# Create the Robot instance.
robot = Supervisor()

marker = robot.getFromDef("ROBOTCOMMAND")
if marker is None:
    print("Could not find DEF ROBOTCOMMAND")
    exit(1)

marker_translation_field = marker.getField("translation")

# The arm's own node: its world pose moves with the rover.
arm_node = robot.getSelf()

# Starting configuration from hw2. The IK cannot start from the all-zero
# pose the arm spawns in (wrist singularity -> singular Jacobian), so the
# arm is driven here first.
HOME_Q = [0.0, -0.934, 1.753, -2.389, -1.571, 1.028]
HOME_TOL = 0.01  # rad

# Get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

# Get all motors (joint actuators)
motors = []
motors.append(robot.getDevice("shoulder_pan_joint"))
motors.append(robot.getDevice("shoulder_lift_joint"))
motors.append(robot.getDevice("elbow_joint"))
motors.append(robot.getDevice("wrist_1_joint"))
motors.append(robot.getDevice("wrist_2_joint"))
motors.append(robot.getDevice("wrist_3_joint"))

# Enable joint position sensors
sensors = []
for m in motors:
    ps = m.getPositionSensor()
    ps.enable(timestep)
    sensors.append(ps)

# Touch sensor on the stylus tip: 1.0 while the tip is pressing something
fingertip = robot.getDevice("fingertip")
fingertip.enable(timestep)
was_touching = False

tt = 0


def visualizeCommand(pose):
    # pose is in the arm's base frame; place the marker in the world frame
    # using the arm's current pose (which changes as the rover drives).
    R_base = np.array(arm_node.getOrientation()).reshape(3, 3)
    p_base = np.array(arm_node.getPosition())
    p_world = R_base @ np.array(pose[:3]) + p_base
    marker_translation_field.setSFVec3f(p_world.tolist())


def getWPose(tt):

    theta_neg = np.deg2rad(-20.0)
    theta_pos = np.deg2rad(20.0)

    if tt < 200:
        # Stroke 1: -10 -> +10
        alpha = tt / 200.0

        initial_pos = np.array([0.6, -0.3, 0.4])
        final_pos   = np.array([0.6, -0.2, 0.1])

        pos = initial_pos + (final_pos - initial_pos) * alpha

        theta_start = theta_neg
        theta_end   = theta_pos

    elif tt < 400:
        # Stroke 2: +10 -> -10
        temp_tt = tt - 200
        alpha = temp_tt / 200.0

        initial_pos = np.array([0.6, -0.2, 0.1])
        final_pos   = np.array([0.6, -0.1, 0.25])

        pos = initial_pos + (final_pos - initial_pos) * alpha

        theta_start = theta_pos
        theta_end   = theta_neg

    elif tt < 600:
        # Stroke 3: -10 -> +10
        temp_tt = tt - 400
        alpha = temp_tt / 200.0

        initial_pos = np.array([0.6, -0.1, 0.25])
        final_pos   = np.array([0.6, 0.0, 0.1])

        pos = initial_pos + (final_pos - initial_pos) * alpha

        theta_start = theta_neg
        theta_end   = theta_pos

    elif tt < 800:
        # Stroke 4: +10 -> -10
        temp_tt = tt - 600
        alpha = temp_tt / 200.0

        initial_pos = np.array([0.6, 0.0, 0.1])
        final_pos   = np.array([0.6, 0.1, 0.4])

        pos = initial_pos + (final_pos - initial_pos) * alpha

        theta_start = theta_pos
        theta_end   = theta_neg

    else:
        alpha = 1.0
        pos = np.array([0.6, 0.1, 0.4])

        theta_start = theta_pos
        theta_end   = theta_neg

    # Linear interpolation of exponential-coordinate rotation
    theta = theta_start + (theta_end - theta_start) * alpha

    # Rotation vector / exponential coordinates about y
    rotvec = [0.0, theta, 0.0]

    return pos.tolist() + rotvec


# Drive to the home configuration before starting IK
for j, motor in enumerate(motors):
    motor.setPosition(HOME_Q[j])

home_steps = 0
while robot.step(timestep) != -1:
    home_steps += 1
    q_now = [s.getValue() for s in sensors]
    if max(abs(a - b) for a, b in zip(q_now, HOME_Q)) < HOME_TOL:
        print(f"Arm reached home after {home_steps} steps")
        break
    if home_steps * timestep > 5000:
        print("Warning: arm did not reach home within 5 s; starting IK anyway")
        break

# Main simulation loop
while robot.step(timestep) != -1:

    print(f"Timestep {tt}")

    desired_pose = getWPose(tt)

    if tt == 0:
        last_q = []
        for sensor in sensors:
            last_q.append(sensor.getValue())

    desired_command = solve_ik(desired_pose, last_q)

    last_q = desired_command

    visualizeCommand(desired_pose)

    for j, motor in enumerate(motors):
        motor.setPosition(desired_command[j])

    touching = fingertip.getValue() > 0.5
    if touching != was_touching:
        print("Fingertip contact" if touching else "Fingertip released")
        was_touching = touching

    tt += 1