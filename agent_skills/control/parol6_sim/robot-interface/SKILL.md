---
name: robot-interface
description: The simulated PAROL6's tools, frames, units, limits, measured motion, gripper, gripper camera, arming, resets and failure handling. Read before composing any robot action or writing robot code.
---

# PAROL6 robot interface (simulation)

A 6-joint PAROL6 desktop arm with an MSG parallel gripper and a camera on the gripper, in a MuJoCo
simulation of a small printed chess board on a table in front of the arm. The same tools, frames and limits
will later drive the real arm, so work as if every command were physical. Commands reach the robot only
through these tools.

## Frames and units

- Base frame: origin at the arm base on the table, z up, x out in front of the arm towards the board.
  Metres and radians. Quaternions are `[x, y, z, w]`.
- Tool point (TCP): between the fingers, 11 mm short of the fingertips. Its z axis is the approach direction
  (out of the gripper), its y axis the line the jaws close along. Every pose tool uses this point.
- Pointing straight down: `quaternion: [1, 0, 0, 0]`. A rotation about base z by yaw keeps it pointing down
  and turns the jaws: `[cos(yaw/2), sin(yaw/2), 0, 0]`.
- Reference heights: table top z = 0; the board is 4 mm thick, so its top is at z = 0.004.

## Tools by level

| Level | Tool | Use it for | Needs arming |
|---|---|---|---|
| Sense | `parol6_status` | joints (measured and commanded), TCP pose, gripper, arming, episode instruction, limits | no |
| | `parol6_observe` | gripper camera image now, saved with depth and calibration; `project` marks base-frame points | no |
| | `parol6_pixel_to_position` | pixels of a saved frame to base-frame points (depth, or a horizontal plane) | no |
| Dry run | `parol6_check` | the same planning and checks as a move, without moving | no |
| Task space | `parol6_move_pose` | TCP to a pose along a straight line; at most 0.12 m and 1.6 rad per call | yes |
| Joint space | `parol6_move_joints` | 6 joint angles, or preset `ready` / `parked`; at most 1.2 rad per joint per call | yes |
| Gripper | `parol6_gripper` | `open`, `close`, or `set` a closure 0..1 | yes |
| Always allowed | `parol6_hold` | stop and report the measured state | no |
| Simulation only | `parol6_reset` | a fresh layout of the task, arm at `ready`, gripper open; returns the new instruction | no |

Choose the highest level that expresses the intent: `parol6_move_pose` for where the gripper should be,
`parol6_move_joints` for postures, recovery and long repositioning. There is no obstacle-aware planner: the
checks know the table and the arm itself, not the board or the pieces. Long motions are sequences of checked
short moves through clear postures, and you keep the gripper clear of pieces by looking.

## Which tool for which motion (measured in this simulation)

| Motion | Tool and arguments | Final error | Duration (simulated) | Avoid when |
|---|---|---|---|---|
| Short reach, approach, descent | `parol6_move_pose` with an explicit quaternion | 0.5 mm median, 0.9 mm worst; 0.14 deg median | 1.75 s for 3-8 cm, 2.2 s for 8-12 cm | the line passes close to a singularity, or leaves the reachable space |
| Posture change, recovery | `parol6_move_joints` | 0.003 rad worst | 1.35 s for 0.25 rad, 2.4 s for 0.5 rad, 4.75 s for 1 rad | a target you have not checked against the table |
| Back to the start posture | `parol6_move_joints` preset `ready` | as above | up to 5 s | |

Moves are timed inside half the joint speed and acceleration limits and settle before the reply. The reply
gives the measured pose and the error to the target.

Pointing straight down, the TCP reaches every point of the board from z = 0.02 m up to 0.10 m. Above that the
far edge drops out: 47 of 49 grid points at 0.13 m, 42 at 0.15 m, 35 at 0.17 m, none at 0.20 m. Such a pose is
refused as "no IK solution along the line": lower the target, tilt the gripper a little, or come from another
direction.

## Neutral pose and recovery

- Neutral: preset `ready`: TCP 0.16 m above the board centre, pointing down, gripper free above the board.
- From an unknown posture: `parol6_hold`, `parol6_status`, rise straight up with `parol6_move_pose`
  (`relative: true`, position `[0, 0, 0.05]`), then preset `ready`.

## Gripper

- MSG parallel gripper, force-limited to about 5 N. `closure` 0 is fully open (105 mm between the jaws), 1 is
  closed.
- The jaws stop on an object. Closing on nothing ends at closure 0.972; closing on a 14 mm pawn stops near
  0.90, and the reply has `stopped_short: true`. That flag is the grasp check. `jaw_gap_mm` is computed from the
  finger travel and reads low (10.7 mm on a 14 mm pawn): compare it between grasps, do not trust its absolute
  value.
- Pattern for a small upright piece: open to about half (`set`, closure 0.5) above it, descend with the TCP
  around mid-height of the piece, close, check `stopped_short`, rise straight up before moving sideways.

## Camera and calibration

- One camera, `gripper`, on the gripper body. It moves with the arm. At `ready` it looks back towards the base
  and sees only the near half of the board; move or tilt the gripper to see the rest.
- `parol6_observe` saves `gripper.jpg` (640x360), depth if the session has it, and `meta.json` with the
  intrinsics `K` and `T_base_cam` (4x4, camera to base, optical frame: z forward, x right, y down) at capture.
- The fingers and the gripper body appear at the image edges; ignore those pixels.

## Limits the backend enforces

| Limit | Value | Refused before moving or stopped while moving |
|---|---|---|
| Joint limits | `parol6_status` lists them; 0.02 rad inside the real arm's firmware range | refused |
| Per call | 0.12 m and 1.6 rad (pose); 1.2 rad per joint (joints, presets exempt) | refused |
| Table clearance | every arm and gripper part stays 6 mm above the table plane (2 mm above the board top) | refused |
| Self-collision | no part of the arm may touch another | refused |
| Episode length | 20000 control steps (about 17 simulated minutes); then reset | stopped |

A refusal is a wall, not a fault: choose another approach, never a way around it.

## Arming and safety

- Motion and gripper tools work only while the operator has armed motion. If they are not armed, ask the
  operator with `request_operator` (kind `help`), saying what you will do, and wait.
- The operator may disarm at any time: a running motion stops at the next control step and the arm holds; the
  error carries the measured `robot_state`.
- Before a motion, look at a fresh image of the space it sweeps.

## Resets and success

`parol6_reset` starts a new layout (board pose, piece squares, clutter) and returns the instruction. You are
not told whether an episode succeeded: judge it from fresh images, as you would on the real arm. Use resets
for test runs of your controller; every run should start from `ready` with the gripper open, as a reset
leaves it.

## Reading errors

A failed tool returns its whole error: `{type, operation, stage, reason}` plus the measured `robot_state`
when it failed during a motion.

| You see | Meaning | Do |
|---|---|---|
| `stage: validation` | nothing moved | fix the cause named in the reason |
| `stage: robot_execution` with `robot_state` | the motion stopped (disarm, episode limit); the arm holds at the measured state | observe, find the cause, plan from the measured state; never resend the same target blindly |

## From code

Python reaches the same tools through `api.runtime.Context`: `ctx.value("parol6_move_pose", position=[x, y, z],
quaternion=[1, 0, 0, 0])`. Calls are serialized with your direct calls; check every reply and stop on the
first unexpected one.
