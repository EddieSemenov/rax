---
name: object-localization
description: Metric positions of object points in the PAROL6 base frame from the gripper camera's RGB image and calibration, by intersecting pixel rays with a known horizontal plane. Use before choosing any approach, grasp or placement target.
---

# Object localization (RGB only, gripper camera)

One camera, `gripper`, rides on the gripper. Every `{{ robot.observe }}` call saves `gripper.jpg` (640x360
RGB) and `meta.json` with the intrinsics `K` and the pose `T_base_cam` (4x4, camera to base, optical frame)
under `{{ vocab.frames }}<frame_id>/`. There is no depth: positions come from intersecting a pixel's ray with
a horizontal plane whose height you know.

## Procedure

1. Point the camera at the area first. At `ready` it looks back towards the base and sees only the near half
   of the board; move the gripper until the object is well inside the image. Looking more steeply down
   makes plane intersection less sensitive to pixel errors.
2. Observe now; never reuse pixels after the arm or anything else moved.
3. Pick pixels where the object meets a surface of known height: the bottom edge of a piece where it stands
   on the board (z = 0.004 m), or a board square corner.
4. Call `{{ robot.pixel }} {frame_id, pixels: [[u, v], ...], plane_z: 0.004}`.
5. Cross-check with a second view from another gripper pose; points should agree within a few millimetres.
   If they do not, the pixel was not on that plane.
6. For an upright piece, the centre of its footprint is the grasp x, y.

To check a target before moving, pass it to `{{ robot.observe }}` as `project: [[x, y, z]]`; it is drawn as a
red cross on the image.
