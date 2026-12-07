---
name: object-localization
description: Metric 3-D positions of visible object points in the PAROL6 base frame from the gripper camera's depth and calibration. Use before choosing any approach, grasp or placement target.
---

# Object localization (RGB-D, gripper camera)

One camera, `gripper`, rides on the gripper. Every `{{ robot.observe }}` call saves a frame under
`{{ vocab.frames }}<frame_id>/`: `gripper.jpg` (640x360 RGB), `gripper_depth.png` (uint16 millimetres,
0 = invalid) and `meta.json` with the intrinsics `K` and the pose `T_base_cam` (4x4, camera to base, optical
frame) at capture time.

## Procedure

1. Point the camera at the area first. At `ready` it looks back towards the base and sees only the near half
   of the board; move the gripper (higher, further back, or tilted) until the object is well inside the image.
2. Observe now; never reuse pixels from an earlier frame after the arm or anything else moved.
3. Find the object in the image. Previews can be downscaled by `preview_scale`; divide preview pixels by it.
4. Call `{{ robot.pixel }} {frame_id, pixels: [[u, v], ...]}` for a few pixels on the object's visible top
   surface. It returns base-frame points from the median depth around each pixel.
5. Cross-check: a pixel on the board should come out at z ~= 0.004 m. A wrong height means a wrong pixel
   (an edge, the gripper, a shadow): pick interior pixels and retry. A second view from another gripper pose
   should agree within a few millimetres.
6. Object centre: average several top-surface points in x, y; height = their z. For a grasp, the TCP goes to
   the centre at roughly (top z - half the object height).

In this simulation depth is exact (measured: board pixels back-project to within 0.3 mm of the board top).
The real camera will be noisier, especially at edges, so build the habit of averaging and cross-checking now.

To check a target before moving, pass it to `{{ robot.observe }}` as `project: [[x, y, z]]`; it is drawn as a
red cross on the image, and the reply gives its pixel (or null when it is behind the camera).

For bulk processing in Python, load the PNG with OpenCV (`cv2.IMREAD_UNCHANGED`) and back-project with `K` and
`T_base_cam` from `meta.json`.
