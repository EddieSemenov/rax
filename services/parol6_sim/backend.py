"""MCP backend for a simulated PAROL6: the parol6-manipulation MuJoCo chess scene (ChessEnv).

The arm, gripper, camera and scene come from a checkout of EddieSemenov/parol6-manipulation, named by the
backend option `parol6_repo`. That repository is read, never changed: this backend builds the environment
through its public interfaces (ChessEnv, Kinematics, motion timing, the limits and keep-out config).

What the agent gets is shaped like the real-arm backend it will later use: checked pose and joint moves, a
gripper, the gripper camera with depth and calibration, a dry run, and a hold. Two things exist only in sim:
- `parol6_reset` gives a fresh layout from the allowed seed bank (dev by default; held-out seeds need the
  operator option `allow_heldout`). The agent is not told which seed it got.
- Task success is judged by the environment with ground truth (ChessEnv.evaluate) and written to
  <session>/sim-episodes.jsonl, which the agent's sandbox cannot read. The agent judges success from images.

Safety layering, outermost first:
  1. Operator arming (services.franka.arming): motion tools refuse unless armed; a running motion stops at
     the next control step once the operator disarms.
  2. This backend: joint limits from configs/parol6_limits.json minus a margin, per-call step caps, and every
     planned path checked on the robot model: each arm and gripper collision geom stays above the table plane,
     no self-collision, and the scene keep-out when the session has a scene. The board and pieces are not
     known to these checks (a real arm would not know them either); the agent sees them through the camera.
  3. ChessEnv: per-step velocity and position clamps from the same limits file.
"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np

from services.franka import arming

WORKSPACE_NAME = 'agent-workspace'
DEFAULTS = {
    'parol6_repo': None,              # required: path to a parol6-manipulation checkout
    'task_name': 'pawn_move',         # a name in configs/tasks.json of that checkout
    'seed_bank': 'dev',               # a bank in configs/seed_banks.json
    'allow_heldout': False,           # operator only: allow seed_bank "heldout" for a reported number
    'scene': None,                    # a scene under assets/scenes/ (e.g. "desk_v0"); None is the bare table
    'observation_size': [360, 640],   # rendered height, width of the gripper camera (full resolution)
    'agent_image_width': 640,         # preview width returned to the agent
    'max_translation_m': 0.12,        # per parol6_move_pose call
    'max_rotation_rad': 1.6,          # per parol6_move_pose call
    'max_joint_step_rad': 1.2,        # per parol6_move_joints call, any joint
    'joint_limit_margin_rad': 0.02,   # inside configs/parol6_limits.json
    'speed_scale': 0.5,               # fraction of the velocity and acceleration limits used by moves
    'line_speed_mps': 0.08,           # average TCP speed asked of straight-line moves
    'table_clearance_m': 0.006,       # every arm and gripper collision geom stays this far above the table
                                      # plane (z = 0); the board is 4 mm thick, so 2 mm above the board top
    'settle_steps_max': 40,           # control steps to wait for the arm and gripper to come to rest
    'max_episode_steps': 20000,       # control steps per episode before parol6_reset is required (about 17 min)
}
LAUNCHER_OPTIONS = ('agent_python', 'protected_paths')
PRESETS = ('ready', 'parked')
PARKED_Q = (0.0, -0.5, -1.2, 0.0, 0.0, 0.0)  # folded down and back; inside the clamped limits


class MotionStopped(RuntimeError):
    """A handled stop: the arm holds at a measured state."""


def _schema(properties=None, required=()):
    return {'type': 'object', 'properties': properties or {}, 'required': list(required),
            'additionalProperties': False}


NUMBER = {'type': 'number'}
VEC3 = {'type': 'array', 'items': NUMBER, 'minItems': 3, 'maxItems': 3}
QUAT = {'type': 'array', 'items': NUMBER, 'minItems': 4, 'maxItems': 4,
        'description': 'TCP orientation quaternion [x, y, z, w] in the base frame.'}
JOINTS = {'type': 'array', 'items': NUMBER, 'minItems': 6, 'maxItems': 6}


def _quat_xyzw(R):
    """Rotation matrix to [x, y, z, w]."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def _matrix(q_xyzw):
    from scipy.spatial.transform import Rotation
    q = np.asarray(q_xyzw, dtype=np.float64)
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n < 0.5:
        raise ValueError('quaternion must be a unit quaternion [x, y, z, w]')
    return Rotation.from_quat(q / n).as_matrix()


def _angle_between(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def _slerp(Ra, Rb, s):
    from scipy.spatial.transform import Rotation, Slerp
    return Slerp([0.0, 1.0], Rotation.from_matrix([Ra, Rb]))([s]).as_matrix()[0]


class Parol6SimBackend:
    mutating = frozenset({'parol6_move_pose', 'parol6_move_joints', 'parol6_gripper'})

    def __init__(self, config, *, env=None):
        self.config = config
        unknown = set(config.backend_options) - set(DEFAULTS) - set(LAUNCHER_OPTIONS)
        if unknown:
            raise ValueError(f'unknown parol6_sim backend options: {sorted(unknown)}')
        self.options = {**DEFAULTS, **config.backend_options}
        repo = self.options['parol6_repo']
        if not repo:
            raise ValueError('parol6_sim needs the backend option parol6_repo (a parol6-manipulation checkout)')
        self.repo = Path(repo).expanduser().resolve()
        if not (self.repo/'src'/'parol6_manipulation').is_dir():
            raise ValueError(f'{self.repo} is not a parol6-manipulation checkout (no src/parol6_manipulation)')
        os.environ.setdefault('MUJOCO_GL', 'egl')
        if str(self.repo/'src') not in sys.path:
            sys.path.insert(0, str(self.repo/'src'))

        from parol6_manipulation.control import motion
        from parol6_manipulation.control.kinematics import Kinematics
        from parol6_manipulation.control.safety import Limits
        from parol6_manipulation.sim import chess
        from parol6_manipulation.sim.env import DT, Action

        self._motion, self._chess, self._Action, self.dt = motion, chess, Action, DT
        tasks = {t.name: t for t in chess.load_tasks()}
        if self.options['task_name'] not in tasks:
            raise ValueError(f"unknown task_name; choose one of {sorted(tasks)}")
        self.tasks = tasks
        banks = json.loads((self.repo/'configs'/'seed_banks.json').read_text())
        bank = self.options['seed_bank']
        if bank not in banks or bank.startswith('_'):
            raise ValueError(f'unknown seed_bank {bank!r}')
        if bank == 'heldout' and self.options['allow_heldout'] is not True:
            raise ValueError('seed_bank "heldout" needs allow_heldout: true (operator only, for a reported number)')
        self.seeds = [int(s) for s in banks[bank]]

        limits = Limits.parol6(self.repo/'configs'/'parol6_limits.json')
        margin = float(self.options['joint_limit_margin_rad'])
        self.q_min, self.q_max = limits.pos_min[:6] + margin, limits.pos_max[:6] - margin
        scale = float(self.options['speed_scale'])
        if not 0.05 <= scale <= 1.0:
            raise ValueError('speed_scale must be 0.05..1.0')
        self.vel, self.acc = limits.vel_max[:6] * scale, limits.acc_max[:6] * scale
        self.g_vel, self.g_acc = limits.vel_max[6:] * scale, limits.acc_max[6:] * scale

        self.env = env or chess.ChessEnv(scene=self.options['scene'])
        try:
            self.kin = Kinematics(limits_file=self.repo/'configs'/'parol6_limits.json')
        except TypeError:  # parol6-manipulation before its IK used the config limits (its PR #12)
            self.kin = Kinematics()
            self.kin.lower = np.maximum(self.kin.lower, limits.pos_min[:6])
            self.kin.upper = np.minimum(self.kin.upper, limits.pos_max[:6])
        self.keepout = None
        if self.options['scene']:
            from parol6_manipulation.control.keepout import Keepout
            self.keepout = Keepout.from_config(self.repo/'configs'/'parol6_limits.json', force=True)
        import mujoco
        from parol6_manipulation.sim.model import ARM_BODIES
        m = self.kin.model
        arm_bodies = {m.body(name).id for name in ARM_BODIES}
        self._arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_bodies and m.geom_contype[g]]
        self._floor = m.geom('floor').id
        self._mujoco = mujoco

        self.workspace = config.root/WORKSPACE_NAME
        self.frames_root = self.workspace/'runtime'/'frames'
        self.depth = config.observation_profile == 'rgbd'
        self.episodes_log = config.root/'sim-episodes.jsonl'
        self._renderer = None
        self._episode = 0
        self._seed_cursor = 0
        self._record = None
        self.last_motion = None
        self._start_episode(self.options['task_name'])

    # ----- episodes ---------------------------------------------------------------------
    def _start_episode(self, task_name):
        self._finish_episode('reset')
        seed = self.seeds[self._seed_cursor % len(self.seeds)]
        self._seed_cursor += 1
        self._episode += 1
        task = self.tasks[task_name]
        self.obs = self.env.reset(task, seed)
        self._record = {'episode': self._episode, 'task': task_name, 'seed': seed,
                        'seed_bank': self.options['seed_bank'], 'started': time.time(), 'steps': 0,
                        'first_success_step': None, 'last': None}

    def _finish_episode(self, why):
        if self._record is None:
            return
        info = self.env.evaluate()
        self._record.update(ended=time.time(), ended_by=why, final=_jsonable(info), steps=self.env.step_count)
        with open(self.episodes_log, 'a') as log:
            log.write(json.dumps(self._record) + '\n')
        self._record = None

    def _step(self, q_target, g_target):
        """One control step towards absolute targets (arm rad, gripper 0..1)."""
        if self.env.step_count >= self.options['max_episode_steps']:
            raise MotionStopped(f"this episode reached {self.options['max_episode_steps']} control steps; "
                                'call parol6_reset for a fresh layout')
        delta = np.asarray(q_target, dtype=np.float64) - self.env.q_cmd
        result = self.env.step(self._Action(joint_delta=delta, gripper=float(g_target)))
        self.obs = result.obs
        if result.info.get('success') and self._record['first_success_step'] is None:
            self._record['first_success_step'] = self.env.step_count
        self._record['last'] = {'goal_met': bool(result.info.get('goal_met')), 'step': self.env.step_count}

    def _guard(self):
        state = arming.read(self.config.root)
        if not state['armed']:
            raise MotionStopped(f"the operator disarmed motion ({state['reason']}); the arm holds")

    def _execute(self, path, gripper_path=None):
        """Run a planned path (rows of arm targets), checking arming at every step, then settle."""
        g = self.env.g_cmd
        try:
            for i, q in enumerate(path):
                self._guard()
                self._step(q, gripper_path[i] if gripper_path is not None else g)
            g_final = gripper_path[-1] if gripper_path is not None and len(gripper_path) else g
            q_final = path[-1] if len(path) else self.env.q_cmd
            for _ in range(int(self.options['settle_steps_max'])):
                self._guard()
                if np.abs(self.obs.joint_vel).max() < 0.02:
                    break
                self._step(q_final, g_final)
        except MotionStopped as exc:
            exc.control_certain = True
            exc.robot_state = self._pose_report()
            raise

    # ----- planning and checks ------------------------------------------------------------
    def _path_problem(self, path):
        """None if every sampled configuration of the path is clear, else the reason."""
        mj, m, d = self._mujoco, self.kin.model, self.kin.data
        clearance = float(self.options['table_clearance_m'])
        rows = list(path[::max(1, len(path) // 30)]) + [path[-1]]
        for q in rows:
            if np.any(q < self.q_min - 1e-9) or np.any(q > self.q_max + 1e-9):
                return 'the path leaves the joint limits'
            self.kin.tcp(q)  # sets the private model to q
            low, low_geom = np.inf, None
            for g in self._arm_geoms:
                dist = mj.mj_geomDistance(m, d, g, self._floor, 0.2, None)
                if dist < low:
                    low, low_geom = dist, g
            if low < clearance:
                return (f'{m.body(m.geom_bodyid[low_geom]).name} would come within {low * 1000:.1f} mm of the table '
                        f'(minimum {clearance * 1000:.0f} mm)')
            mj.mj_collision(m, d)
            for c in d.contact[:d.ncon]:
                if c.geom1 != self._floor and c.geom2 != self._floor:
                    return (f'self-collision between {m.body(m.geom_bodyid[c.geom1]).name} and '
                            f'{m.body(m.geom_bodyid[c.geom2]).name}')
            if self.keepout is not None:
                problem = self.keepout.breach(np.append(q, self.env.g_cmd))
                if problem:
                    return f'scene keep-out: {problem}'
        return None

    def _joint_goal(self, positions=None, preset=None):
        if (positions is None) == (preset is None):
            raise ValueError('give exactly one of positions or preset')
        if preset is not None:
            goal = self._chess.READY_Q.copy() if preset == 'ready' else np.array(PARKED_Q)
        else:
            goal = np.asarray(positions, dtype=np.float64)
        if not np.all(np.isfinite(goal)):
            raise ValueError('positions must be finite')
        bad = [i for i in range(6) if not self.q_min[i] <= goal[i] <= self.q_max[i]]
        if bad:
            raise ValueError('joint target outside the limits minus margin for joint(s) '
                             f'{bad}: limits {np.round(self.q_min, 4).tolist()} .. {np.round(self.q_max, 4).tolist()}')
        return goal

    def _plan_joints(self, goal, preset=False):
        start = self.env.q_cmd.copy()
        step = float(np.max(np.abs(goal - start)))
        if step > self.options['max_joint_step_rad'] and not preset:
            raise ValueError(f"joint move of {step:.2f} rad exceeds {self.options['max_joint_step_rad']} rad per "
                             'call; split it')
        path = self._motion.joint_move(start, goal, self.vel, self.acc, self.dt)
        problem = self._path_problem(path)
        if problem:
            raise ValueError(f'joint path refused: {problem}')
        return path

    def _pose_goal(self, position, quaternion=None, relative=False):
        p0, R0 = self.kin.tcp(self.env.q_cmd)
        position = np.asarray(position, dtype=np.float64)
        if not np.all(np.isfinite(position)):
            raise ValueError('position must be finite')
        if relative:
            position = p0 + position
        R = R0 if quaternion is None else _matrix(quaternion)
        dist = float(np.linalg.norm(position - p0))
        if dist > self.options['max_translation_m']:
            raise ValueError(f"move of {dist:.3f} m exceeds {self.options['max_translation_m']} m per call; "
                             'split it into shorter moves')
        turn = _angle_between(R0, R)
        if turn > self.options['max_rotation_rad']:
            raise ValueError(f"rotation of {turn:.2f} rad exceeds {self.options['max_rotation_rad']} rad per call")
        return p0, R0, position, R

    def _plan_line(self, p0, R0, p1, R1):
        """Straight TCP line with the orientation interpolated, timed inside the joint limits."""
        motion = self._motion
        length = float(np.linalg.norm(p1 - p0)) + 0.05 * _angle_between(R0, R1)
        n = max(4, math.ceil(1.875 * length / self.options['line_speed_mps'] / self.dt))
        q_start = self.env.q_cmd.copy()
        for _ in range(10):
            q, path = q_start, []
            for s in motion.min_jerk(np.arange(1, n + 1) / n):
                # Solve tightly: loose waypoints make a jittery joint path whose accelerations never fit the
                # limits. Accept the solver's default tolerance (0.2 mm, 2 mrad) when it cannot get tighter.
                r = self.kin.ik(q, p0 + s * (p1 - p0), _slerp(R0, R1, float(s)), iters=200, pos_tol=1e-5,
                                rot_tol=1e-4)
                if not (r.ok or (r.pos_error <= 2e-4 and r.rot_error <= 2e-3)):
                    raise ValueError(f'no IK solution along the line at {np.round(p0 + s * (p1 - p0), 3).tolist()} '
                                     f'(position error {r.pos_error * 1000:.1f} mm); choose another pose or '
                                     'orientation, or move in joint space first')
                q = r.q
                path.append(q)
            path = np.array(path)
            if motion.within_limits(path, q_start, self.vel, self.acc, self.dt):
                break
            n = math.ceil(n * 1.3)
        else:
            raise ValueError('the line could not be slowed enough to stay inside the joint limits')
        if float(np.max(np.abs(np.diff(np.vstack([q_start, path]), axis=0)))) > 0.25:
            raise ValueError('the line passes close to a singularity (a joint jumps); split it or move in joint '
                             'space first')
        problem = self._path_problem(path)
        if problem:
            raise ValueError(f'line refused: {problem}')
        return path

    # ----- tool definitions -------------------------------------------------------------
    def tools(self):
        o = self.options
        lim = f'{np.round(self.q_min, 3).tolist()} .. {np.round(self.q_max, 3).tolist()} rad'
        return [
            {'name': 'parol6_status', 'inputSchema': _schema(),
             'description': 'Robot state without moving: joints (measured and commanded), TCP pose (base frame, '
                            'quaternion [x, y, z, w]), gripper closure, whether motion is armed, the episode and its '
                            f'instruction, and the limits. Joint limits: {lim}.'},
            {'name': 'parol6_observe', 'description':
                'Render the gripper camera now. Returns a downscaled image plus the measured state; the full '
                'resolution RGB' + (' and depth (uint16 millimetre PNG, 0 = invalid)' if self.depth else '') +
                ' and a meta.json with intrinsics K and T_base_cam (optical frame: z forward, x right, y down) '
                'are saved under runtime/frames/<frame_id>/. Use frame_id with parol6_pixel_to_position. '
                'project: base-frame points to mark on the image.',
             'inputSchema': _schema({'project': {'type': 'array', 'items': VEC3, 'maxItems': 16}})},
            {'name': 'parol6_pixel_to_position', 'description':
                'Base-frame 3-D points for pixels of a saved frame (full-resolution pixel coordinates). ' +
                ('Uses the median valid depth in a (2*radius+1)^2 window; ' if self.depth else '') +
                'plane_z instead intersects the pixel ray with the horizontal plane z = plane_z (m).',
             'inputSchema': _schema({'frame_id': {'type': 'string'},
                                     'pixels': {'type': 'array', 'minItems': 1, 'maxItems': 64,
                                                'items': {'type': 'array', 'items': NUMBER, 'minItems': 2,
                                                          'maxItems': 2}},
                                     'radius': {'type': 'integer', 'minimum': 0, 'maximum': 15},
                                     'plane_z': {'type': 'number', 'minimum': -0.05, 'maximum': 0.5}},
                                    ['frame_id', 'pixels'])},
            {'name': 'parol6_check', 'description':
                'Dry run of a parol6_move_pose or parol6_move_joints call: the same checks and planning, no motion '
                'and no arming needed. Returns whether it would run, the reason if not, the planned duration and '
                'the final TCP pose.',
             'inputSchema': _schema({'move_pose': {'type': 'object'}, 'move_joints': {'type': 'object'}})},
            {'name': 'parol6_move_pose', 'description':
                'Move the TCP (between the fingertips, 11 mm short of their ends; z is the approach direction, '
                'y the jaw axis) to a base-frame pose along a straight line, orientation interpolated, and wait '
                f"until it settles. At most {o['max_translation_m']} m and {o['max_rotation_rad']} rad per call. "
                'Omit quaternion to keep the current orientation; relative=true adds position to the current TCP '
                'position. The whole path is checked (joint limits, fingertips above the table, links above the '
                'table) before moving. Requires operator arming. Returns the measured pose and error.',
             'inputSchema': _schema({'position': VEC3, 'quaternion': QUAT, 'relative': {'type': 'boolean'}},
                                    ['position'])},
            {'name': 'parol6_move_joints', 'description':
                'Joint-space minimum-jerk move. positions: 6 joint angles (rad: base, shoulder, elbow, wrist_1, '
                'wrist_2, wrist_3); or preset "ready" (TCP 0.16 m above the board centre, pointing down; the '
                'gripper camera looks back towards the base and sees the near half of the board) or "parked". At '
                f"most {o['max_joint_step_rad']} rad on any joint per call (presets are exempt). The whole path is "
                'checked before moving. Requires operator arming.',
             'inputSchema': _schema({'positions': JOINTS, 'preset': {'type': 'string', 'enum': list(PRESETS)}})},
            {'name': 'parol6_gripper', 'description':
                'MSG parallel gripper, force-limited. closure 0 = fully open (105 mm between the jaws), 1 = closed. '
                'open, close, or set to closure. The jaws stop on an object, so a measured closure below the '
                'command means something is between them. Requires operator arming.',
             'inputSchema': _schema({'action': {'type': 'string', 'enum': ['open', 'close', 'set']},
                                     'closure': {'type': 'number', 'minimum': 0, 'maximum': 1}}, ['action'])},
            {'name': 'parol6_hold', 'inputSchema': _schema(),
             'description': 'Hold the current pose and report it. Always allowed.'},
            {'name': 'parol6_reset', 'description':
                'Start a fresh layout of the task (simulation only): the arm returns to the ready pose with the '
                'gripper open, and the board and pieces are placed anew. Returns the new instruction. Use it '
                f"for test runs of your controller. task: one of {sorted(self.tasks)} (default: this session's).",
             'inputSchema': _schema({'task': {'type': 'string', 'enum': sorted(self.tasks)}})},
        ]

    # ----- validation (before any motion) -------------------------------------------------
    def _require_armed(self):
        state = arming.read(self.config.root)
        if not state['armed']:
            raise PermissionError(f"motion is not armed ({state['reason']}); the operator arms motion")

    def validate(self, name, arguments):
        schema = next((tool['inputSchema'] for tool in self.tools() if tool['name'] == name), None)
        if schema is not None:
            unknown = sorted(set(arguments) - set(schema['properties']))
            if unknown:
                raise ValueError(f'{name} does not take {unknown}; it takes {sorted(schema["properties"])}')
            missing = sorted(set(schema['required']) - set(arguments))
            if missing:
                raise ValueError(f'{name} needs {missing}')
        if name == 'parol6_move_pose':
            self._plan_line(*self._pose_goal(**arguments))
        elif name == 'parol6_move_joints':
            self._plan_joints(self._joint_goal(**arguments), preset='preset' in arguments)
        elif name == 'parol6_gripper':
            if (arguments['action'] == 'set') != ('closure' in arguments):
                raise ValueError('closure is given with action "set", and only then')
        elif name == 'parol6_pixel_to_position':
            self._frame_dir(arguments['frame_id'])
        elif name == 'parol6_check':
            if len(arguments) != 1:
                raise ValueError('give exactly one of move_pose or move_joints')
        if name in self.mutating:
            self._require_armed()

    # ----- calls --------------------------------------------------------------------------
    def call(self, name, arguments):
        handler = getattr(self, '_' + name.removeprefix('parol6_'), None)
        if handler is None or name not in {tool['name'] for tool in self.tools()}:
            raise ValueError(f'unknown tool {name}')
        return handler(**arguments)

    def _pose_report(self):
        o = self.obs
        p, R = self.kin.tcp(o.joint_pos)
        return {'joints': np.round(o.joint_pos, 4).tolist(), 'joints_commanded': np.round(o.joint_cmd, 4).tolist(),
                'tcp_position': np.round(p, 4).tolist(), 'tcp_quaternion': np.round(_quat_xyzw(R), 4).tolist(),
                'gripper_closure': round(float(o.gripper), 3), 'gripper_commanded': round(float(o.gripper_cmd), 3)}

    def _status(self):
        return self.status(), []

    def _hold(self):
        self._execute(np.array([self.env.q_cmd.copy()]))
        return {'held': True, **self._pose_report()}, []

    def _move_joints(self, positions=None, preset=None):
        path = self._plan_joints(self._joint_goal(positions, preset), preset=preset is not None)
        self._require_armed()
        started = self.env.step_count
        self._execute(path)
        goal = path[-1]
        result = {'steps': self.env.step_count - started,
                  'sim_seconds': round((self.env.step_count - started) * self.dt, 2),
                  'max_joint_error_rad': round(float(np.abs(self.obs.joint_pos - goal).max()), 4),
                  **self._pose_report()}
        self.last_motion = {'tool': 'parol6_move_joints', **result}
        return result, []

    def _move_pose(self, position, quaternion=None, relative=False):
        p0, R0, p1, R1 = self._pose_goal(position, quaternion, relative)
        path = self._plan_line(p0, R0, p1, R1)
        self._require_armed()
        started = self.env.step_count
        self._execute(path)
        p, R = self.kin.tcp(self.obs.joint_pos)
        result = {'steps': self.env.step_count - started,
                  'sim_seconds': round((self.env.step_count - started) * self.dt, 2),
                  'position_error_mm': round(float(np.linalg.norm(p - p1)) * 1000, 2),
                  'orientation_error_deg': round(math.degrees(_angle_between(R, R1)), 2),
                  'target_position': np.round(p1, 4).tolist(),
                  'target_quaternion': np.round(_quat_xyzw(R1), 4).tolist(), **self._pose_report()}
        self.last_motion = {'tool': 'parol6_move_pose', **result}
        return result, []

    def _gripper(self, action, closure=None):
        self._require_armed()
        target = {'open': 0.0, 'close': 1.0}.get(action, closure)
        target = float(np.clip(target, 0.0, 1.0))
        g_path = self._motion.joint_move(np.array([self.env.g_cmd]), np.array([target]), self.g_vel, self.g_acc,
                                         self.dt)[:, 0]
        q = self.env.q_cmd.copy()
        rest = np.full(6, target)  # a few more steps at the target so the jaws come to rest on an object
        self._execute(np.repeat(q[None, :], len(g_path) + len(rest), axis=0), np.concatenate([g_path, rest]))
        measured = float(self.obs.gripper)
        return {'action': action, 'closure_commanded': round(target, 3), 'closure': round(measured, 3),
                'jaw_gap_mm': round((1.0 - measured) * 105.0, 1),
                'stopped_short': bool(target - measured > 0.03), **self._pose_report()}, []

    def _reset(self, task=None):
        self._start_episode(task or self.options['task_name'])
        return {'episode': self._episode, 'instruction': self.env.instruction, **self._pose_report()}, []

    def _check(self, move_pose=None, move_joints=None):
        try:
            if move_pose is not None:
                unknown = set(move_pose) - {'position', 'quaternion', 'relative'}
                if unknown or 'position' not in move_pose:
                    raise ValueError('move_pose takes position, quaternion, relative')
                path = self._plan_line(*self._pose_goal(**move_pose))
            else:
                unknown = set(move_joints) - {'positions', 'preset'}
                if unknown:
                    raise ValueError('move_joints takes positions or preset')
                path = self._plan_joints(self._joint_goal(**move_joints), preset='preset' in move_joints)
        except ValueError as exc:
            return {'would_run': False, 'reason': str(exc)}, []
        p, R = self.kin.tcp(path[-1])
        return {'would_run': True, 'planned_steps': len(path), 'planned_sim_seconds': round(len(path) * self.dt, 2),
                'final_joints': np.round(path[-1], 4).tolist(), 'final_tcp_position': np.round(p, 4).tolist(),
                'final_tcp_quaternion': np.round(_quat_xyzw(R), 4).tolist(),
                'armed': arming.read(self.config.root)['armed']}, []

    # ----- observation --------------------------------------------------------------------
    def _camera(self):
        import mujoco
        h, w = self.options['observation_size']
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.env.model, height=int(h), width=int(w))
            self._vopt = mujoco.MjvOption()
            self._vopt.sitegroup[:] = 0  # hide the TCP marker
        m, d = self.env.model, self.env.data
        cam = m.camera(self._chess.CAMERA).id
        fovy = math.radians(float(m.cam_fovy[cam]))
        f = (h / 2.0) / math.tan(fovy / 2.0)
        K = [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]]
        R_mj = d.cam_xmat[cam].reshape(3, 3)
        T = np.eye(4)
        T[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (-z forward, y up) to optical
        T[:3, 3] = d.cam_xpos[cam]
        return cam, K, T

    def _render(self):
        cam, K, T = self._camera()
        r = self._renderer
        r.update_scene(self.env.data, camera=cam, scene_option=self._vopt)
        rgb = r.render().copy()
        depth = None
        if self.depth:
            r.enable_depth_rendering()
            r.update_scene(self.env.data, camera=cam, scene_option=self._vopt)
            depth = r.render().copy()
            r.disable_depth_rendering()
        return rgb, depth, K, T

    def _frame_dir(self, frame_id):
        if not isinstance(frame_id, str) or not frame_id.isalnum():
            raise ValueError('invalid frame_id')
        path = self.frames_root/frame_id
        if not (path/'meta.json').is_file():
            raise ValueError(f'unknown frame_id {frame_id}')
        return path

    def _observe(self, project=None):
        import cv2 as cv
        rgb, depth, K, T = self._render()
        frame_id = time.strftime('%Y%m%d%H%M%S') + uuid.uuid4().hex[:6]
        out = self.frames_root/frame_id
        out.mkdir(parents=True, exist_ok=True)
        bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        cv.imwrite(str(out/'gripper.jpg'), bgr, [cv.IMWRITE_JPEG_QUALITY, 92])
        if depth is not None:
            mm = np.where(np.isfinite(depth) & (depth > 0) & (depth < 10.0), np.round(depth * 1000.0), 0)
            cv.imwrite(str(out/'gripper_depth.png'), mm.astype(np.uint16))
        h, w = rgb.shape[:2]
        marks = []
        for point in project or []:
            pc = np.linalg.inv(T) @ np.append(np.asarray(point, dtype=np.float64), 1.0)
            if pc[2] <= 1e-6:
                marks.append(None)
                continue
            u = K[0][0] * pc[0] / pc[2] + K[0][2]
            v = K[1][1] * pc[1] / pc[2] + K[1][2]
            marks.append([round(u, 1), round(v, 1)])
            cv.drawMarker(bgr, (int(round(u)), int(round(v))), (0, 0, 255), cv.MARKER_CROSS, 20, 2)
        meta = {'frame_id': frame_id, 'time': time.time(), 'episode': self._episode, 'step': self.env.step_count,
                **self._pose_report(), 'depth_units': 'mm (uint16, 0 = invalid)',
                'cameras': {'gripper': {'rgb': 'gripper.jpg', 'depth': 'gripper_depth.png' if depth is not None else None,
                                        'K': K, 'width': w, 'height': h, 'T_base_cam': np.round(T, 6).tolist()}}}
        (out/'meta.json').write_text(json.dumps(meta, indent=1))
        scale = min(1.0, self.options['agent_image_width'] / w)
        small = cv.resize(bgr, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA) if scale < 1 else bgr
        ok, jpeg = cv.imencode('.jpg', small, [cv.IMWRITE_JPEG_QUALITY, 85])
        images = [{'type': 'image', 'mimeType': 'image/jpeg', 'data': base64.b64encode(jpeg).decode()}]
        return {'frame_id': frame_id, 'directory': f'runtime/frames/{frame_id}', 'images_in_order': ['gripper'],
                'preview_scale': round(scale, 4), 'width': w, 'height': h,
                **({'projected_pixels': marks} if project else {}), **self._pose_report()}, images

    def _pixel_to_position(self, frame_id, pixels, radius=2, plane_z=None):
        import cv2 as cv
        directory = self._frame_dir(frame_id)
        meta = json.loads((directory/'meta.json').read_text())
        entry = meta['cameras']['gripper']
        K, T = np.asarray(entry['K']), np.asarray(entry['T_base_cam'])
        depth = None
        if plane_z is None:
            if not entry['depth']:
                raise ValueError('this frame has no depth; pass plane_z to intersect with a horizontal plane')
            depth = cv.imread(str(directory/entry['depth']), cv.IMREAD_UNCHANGED)
        points = []
        for u, v in pixels:
            if not (0 <= u < entry['width'] and 0 <= v < entry['height']):
                points.append({'pixel': [u, v], 'error': 'outside the image'})
                continue
            ray_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            if depth is None:
                ray = T[:3, :3] @ ray_cam
                if abs(ray[2]) < 1e-9 or (plane_z - T[2, 3]) / ray[2] <= 0:
                    points.append({'pixel': [u, v], 'error': 'the ray does not meet that plane in front of the camera'})
                    continue
                t = (plane_z - T[2, 3]) / ray[2]
                p = T[:3, 3] + t * ray
                points.append({'pixel': [u, v], 'position': np.round(p, 4).tolist(), 'method': 'plane'})
                continue
            r = int(radius)
            ui, vi = int(round(u)), int(round(v))
            window = depth[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1]
            valid = window[window > 0]
            if valid.size == 0:
                points.append({'pixel': [u, v], 'error': 'no valid depth here'})
                continue
            z = float(np.median(valid)) / 1000.0
            p = (T @ np.append(ray_cam * z, 1.0))[:3]
            points.append({'pixel': [u, v], 'position': np.round(p, 4).tolist(), 'depth_m': round(z, 4),
                           'valid_fraction': round(valid.size / window.size, 2), 'method': 'depth'})
        return {'frame_id': frame_id, 'camera': 'gripper', 'points': points}, []

    # ----- harness hooks --------------------------------------------------------------------
    def status(self):
        armed = arming.read(self.config.root)
        return {'robot': 'parol6_sim', 'simulated': True, 'armed': armed['armed'],
                **({} if armed['armed'] else {'not_armed_reason': armed['reason']}),
                'episode': self._episode, 'instruction': self.env.instruction,
                'episode_steps': self.env.step_count, 'episode_step_limit': self.options['max_episode_steps'],
                'control_hz': round(1.0 / self.dt, 1), **self._pose_report(),
                'joint_limits': {'min': np.round(self.q_min, 4).tolist(), 'max': np.round(self.q_max, 4).tolist()},
                'last_motion': self.last_motion}

    def close(self):
        if getattr(self, '_record', None) is not None:
            self._finish_episode('session end')
        if getattr(self, '_renderer', None) is not None:
            self._renderer.close()
            self._renderer = None
        env = getattr(self, 'env', None)
        if env is not None:
            env.close()
            self.env = None


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
