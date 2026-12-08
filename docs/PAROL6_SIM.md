# Simulated PAROL6 (`parol6_sim`)

This backend runs the RAX harness on a simulated PAROL6 desktop arm: the MuJoCo chess scene from
[EddieSemenov/parol6-manipulation](https://github.com/EddieSemenov/parol6-manipulation). The agent gets the same
kind of tools a real-arm backend gives (checked pose and joint moves, a gripper, a calibrated camera, a dry run,
a hold), so what it learns here, and the controllers it writes, carry over to the real arm later.

## How it fits together

- The backend (`services/parol6_sim/backend.py`) builds `ChessEnv` from a parol6-manipulation checkout named by
  the backend option `parol6_repo`. It uses that repository's environment, kinematics, motion timing and limits,
  and changes nothing in it.
- Every planned path is checked on the robot model before the arm moves: joint limits (the real arm's firmware
  range, from `configs/parol6_limits.json`, minus 0.02 rad), every arm and gripper collision geom 6 mm above the
  table plane, no self-collision, and per-call step caps. The board and the pieces are not known to these
  checks: the agent finds them with the camera, as it would on the real arm.
- Operator arming works as on the real branches: motion refuses until armed, and a disarm stops a running motion
  at the next control step.
- `parol6_reset` gives the agent a fresh layout from the `dev` seed bank. It is not told which seed.
- Task success is judged by the environment with ground truth and written to `<session>/sim-episodes.jsonl`, one
  record per episode (seed, first success step, final placement error). The agent's sandbox cannot read that
  file or the parol6-manipulation checkout.

## Setup

1. Clone parol6-manipulation next to this repository and set up its environment as its README says.
2. The robot service's Python needs this branch's requirements (`numpy`, `scipy`, `opencv-python`, `pyyaml`,
   `jinja2`, `pillow`, `pytest`) plus parol6-manipulation's (`mujoco`, `trimesh`, ...). The simplest way is one
   environment with both sets; point `RAX_PYTHON` at it.
3. Rendering is headless: the backend sets `MUJOCO_GL=egl` unless you set it yourself.
4. Copy `examples/parol6_sim.json` and set `parol6_repo` to the absolute path of the checkout.

## Run a session

```bash
$RAX_PYTHON scripts/configure_session.py --task pawn_move --task-file task.md \
    --robot parol6_sim --backend-options parol6_sim.json
bash scripts/start_agent.sh --config <session>/operator-input.json
scripts/arm_robot.py <session> arm        # motion stays refused until you arm it
```

A task file can be as short as: "Move chess pieces as the episode instruction says (see `parol6_status` or
`parol6_reset`). The piece must end upright on the target square, and the other pieces must not move."

Afterwards, `<session>/sim-episodes.jsonl` holds the verdicts. For a reported number, run a separate session
with `"seed_bank": "heldout", "allow_heldout": true`; never tune on it.

## Backend options

`DEFAULTS` in `services/parol6_sim/backend.py` lists every option with its default; an unknown option is
refused. The main ones: `task_name` (`pawn_move` or `pawn_move_clutter`), `seed_bank`, `scene` (for example
`desk_v0`, which also turns on the scene keep-out), `speed_scale`, `max_translation_m`, `max_joint_step_rad`,
`table_clearance_m`.

## Measured in this simulation (2026-12-07)

| Quantity | Value |
|---|---|
| `parol6_move_pose` final error | 0.48 mm median, 0.86 mm worst (43 random moves); 0.14 deg median orientation |
| `parol6_move_pose` duration | 1.75 s simulated for 3-8 cm, 2.2 s for 8-12 cm |
| `parol6_move_joints` final error | 0.003 rad worst |
| Reach pointing straight down | whole board up to z = 0.10 m; 47/49 grid points at 0.13 m, none at 0.20 m |
| Gripper closure | 0.972 closing on nothing, 0.898 on a 14 mm pawn (`stopped_short: true`) |
| Disarm in mid-motion | stops at the next 50 ms control step, arm held, measured state returned |
| Scripted pick and place through the tools (ground-truth poses) | 10/10 `pawn_move`, 10/10 `pawn_move_clutter` on the dev seeds, 0.2-0.6 mm placement error |

## Changes to the shared harness

The shared skills and instructions were written for the Franka. To run a second robot without forking them:

- `ROBOT_FACTS` gained `move_joints`, `stream`, `reset`, `neutral`, `simulated` and (for PAROL6)
  `exterior_cameras`. The task skills use these instead of `franka_*` names.
- `live-stream` is left out when the robot has no recorder, and `wrist-camera-inspection` when it has no
  exterior cameras.
- With `simulated: true`, the instructions say the arm is simulated and ask the agent to work as if it were real,
  and resets come from `parol6_reset` instead of `request_operator`.
- The launcher adds `parol6_repo` to the sandbox's protected paths and `sim-episodes.jsonl` to the session's
  private files.

The Franka workspace renders as before (`local_tests/unit/test_workspace.py`).
