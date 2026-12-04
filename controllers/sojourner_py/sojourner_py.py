"""sojourner_py controller: shows the rover's camera feeds with OpenCV.

- "camera": overview camera on the mast at the back of the rover.
- "front_camera": key-detection camera at the front of the deck.
- "front_range_finder": depth sensor with the same pose, field of view and
  resolution as front_camera, so depth[v, u] is the depth of pixel (u, v).
  Depth is measured along the camera's optical axis (not along the ray).
"""

from controller import Robot
import numpy as np
import cv2

DISPLAY_SCALE = 0.5   # windows are shown at half resolution
DEPTH_VIEW_MAX = 1.0  # metres mapped to the far end of the depth colour map

robot = Robot()
timestep = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(timestep)

front_camera = robot.getDevice("front_camera")
front_camera.enable(timestep)

range_finder = robot.getDevice("front_range_finder")
range_finder.enable(timestep)


def camera_image(cam):
    """Camera image as an HxWx4 BGRA uint8 array, or None before the first frame."""
    image = cam.getImage()
    if image is None:
        return None
    return np.frombuffer(image, np.uint8).reshape((cam.getHeight(), cam.getWidth(), 4))


def depth_image(rf):
    """Range finder depth in metres as an HxW float32 array (a copy)."""
    buffer = rf.getRangeImage(data_type="buffer")
    return np.ctypeslib.as_array(buffer, shape=(rf.getHeight(), rf.getWidth())).copy()


def show(name, image):
    cv2.imshow(name, cv2.resize(image, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))


while robot.step(timestep) != -1:
    overview = camera_image(camera)
    if overview is not None:
        show("Sojourner Camera", overview)

    front = camera_image(front_camera)
    if front is not None:
        show("Front Camera", front)

    depth = depth_image(range_finder)
    near = np.clip(depth / DEPTH_VIEW_MAX, 0.0, 1.0)
    show("Front Depth", cv2.applyColorMap((255 * (1.0 - near)).astype(np.uint8), cv2.COLORMAP_JET))

    cv2.waitKey(1)
