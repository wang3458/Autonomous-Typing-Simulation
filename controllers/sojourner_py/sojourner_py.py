"""sojourner_py controller."""

# You may need to import some classes of the controller module. Ex:
#  from controller import Robot, Motor, DistanceSensor
from controller import Robot
import numpy as np
import cv2

# create the Robot instance.
robot = Robot()

# get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

# Initialize the camera
camera = robot.getDevice("camera")
camera.enable(timestep)

# You should insert a getDevice-like function in order to get the
# instance of a device of the robot. Something like:
#  motor = robot.getDevice('motorname')
#  ds = robot.getDevice('dsname')
#  ds.enable(timestep)

# Main loop:
# - perform simulation steps until Webots is stopping the controller
while robot.step(timestep) != -1:
    # Read the sensors
    
    # Read the camera image data
    image = camera.getImage()
    
    # Process the image data
    if image is not None:
        width = camera.getWidth()
        height = camera.getHeight()
    
        # Convert Webots raw image buffer to a numpy array
        image_array = np.frombuffer(image, np.uint8).reshape((height, width, 4)) # BGRA format
    
        # Show the image using OpenCV
        cv2.imshow("Sojourner Camera", image_array)
        cv2.waitKey(1)  # Refresh the window
    
    # Process sensor data here.

    # Enter here functions to send actuator commands, like:
    #  motor.setPosition(10.0)
    pass

# Enter here exit cleanup code.
