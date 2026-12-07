"""The simulated PAROL6 backend (services/parol6_sim) against a parol6-manipulation checkout.

Needs MuJoCo and a checkout of EddieSemenov/parol6-manipulation: PAROL6_MANIPULATION_REPO, or a sibling
directory named parol6-manipulation. Skipped otherwise. Nothing here touches hardware.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get('PAROL6_MANIPULATION_REPO', ROOT.parent/'parol6-manipulation'))
pytest.importorskip('mujoco')
if not (REPO/'src'/'parol6_manipulation').is_dir():
    pytest.skip(f'no parol6-manipulation checkout at {REPO}', allow_module_level=True)
os.environ.setdefault('MUJOCO_GL', 'egl')

from services.controller.config import Configuration  # noqa: E402
from services.franka import arming  # noqa: E402
from services.parol6_sim.backend import MotionStopped, Parol6SimBackend  # noqa: E402
from services.workspace import ROBOT_FACTS  # noqa: E402

DOWN = [1.0, 0.0, 0.0, 0.0]


def make(artifact_root, profile='rgbd', **options):
    config = Configuration(root=artifact_root/'session', task='pawn', robot='parol6_sim',
                           observation_profile=profile, backend_options={'parol6_repo': str(REPO), **options})
    (config.root/'agent-workspace').mkdir(parents=True, exist_ok=True)
    return Parol6SimBackend(config)


def run(backend, name, **arguments):
    backend.validate(name, arguments)
    return backend.call(name, arguments)


@pytest.fixture
def armed(artifact_root):
    backend = make(artifact_root)
    arming.write(backend.config.root, True, by='test')
    yield backend
    backend.close()


def test_options_are_checked(artifact_root):
    with pytest.raises(ValueError, match='unknown parol6_sim backend options'):
        make(artifact_root, speed=3)
    with pytest.raises(ValueError, match='allow_heldout'):
        make(artifact_root, seed_bank='heldout')
    config = Configuration(root=artifact_root/'s2', task='pawn', robot='parol6_sim')
    with pytest.raises(ValueError, match='parol6_repo'):
        Parol6SimBackend(config)


def test_tools_match_the_workspace_facts(armed):
    names = {tool['name'] for tool in armed.tools()}
    assert names == set(ROBOT_FACTS['parol6_sim']['tools'])
    for tool in armed.tools():
        assert tool['inputSchema']['additionalProperties'] is False


def test_motion_needs_arming(artifact_root):
    backend = make(artifact_root)
    try:
        with pytest.raises(PermissionError, match='not armed'):
            backend.validate('parol6_move_joints', {'preset': 'ready'})
        assert run(backend, 'parol6_status')[0]['armed'] is False
    finally:
        backend.close()


def test_limits_and_table_are_refused_before_moving(armed):
    q_before = armed.env.q_cmd.copy()
    with pytest.raises(ValueError, match='outside the limits'):
        run(armed, 'parol6_move_joints', positions=[0, 0, 0, 0, 3.0, 0])
    with pytest.raises(ValueError, match='per call'):
        run(armed, 'parol6_move_pose', position=[0.5, 0.0, 0.1])
    assert np.allclose(armed.env.q_cmd, q_before)
    run(armed, 'parol6_move_pose', position=[0.21, 0.0, 0.08], quaternion=DOWN)
    q_low = armed.env.q_cmd.copy()
    with pytest.raises(ValueError, match='of the table'):
        run(armed, 'parol6_move_pose', position=[0.21, 0.0, 0.0], quaternion=DOWN)
    assert np.allclose(armed.env.q_cmd, q_low)


def test_pose_move_lands_within_a_millimetre(armed):
    value, _ = run(armed, 'parol6_move_pose', position=[0.03, 0.04, -0.06], relative=True, quaternion=DOWN)
    assert value['position_error_mm'] < 1.5 and value['orientation_error_deg'] < 0.5
    check, _ = run(armed, 'parol6_check', move_pose={'position': [0.0, 0.0, -0.1], 'relative': True})
    assert check['would_run'] is False and 'table' in check['reason']


def test_disarm_stops_a_running_motion(armed):
    steps = {'n': 0}
    original = armed._step

    def step(q, g):
        steps['n'] += 1
        if steps['n'] == 3:
            arming.write(armed.config.root, False, reason='test')
        return original(q, g)

    armed._step = step
    with pytest.raises(MotionStopped) as stop:
        run(armed, 'parol6_move_pose', position=[0.0, 0.08, -0.05], relative=True, quaternion=DOWN)
    assert stop.value.control_certain is True and 'tcp_position' in stop.value.robot_state
    assert steps['n'] == 3


def test_observe_saves_calibrated_depth(armed):
    board_point = [0.15, 0.0, 0.004]
    value, images = run(armed, 'parol6_observe', project=[board_point])
    assert len(images) == 1 and images[0]['mimeType'] == 'image/jpeg'
    folder = armed.workspace/value['directory']
    meta = json.loads((folder/'meta.json').read_text())
    assert (folder/'gripper.jpg').is_file() and (folder/'gripper_depth.png').is_file()
    assert np.asarray(meta['cameras']['gripper']['T_base_cam']).shape == (4, 4)
    u, v = value['projected_pixels'][0]
    points, _ = run(armed, 'parol6_pixel_to_position', frame_id=value['frame_id'], pixels=[[u, v]])
    assert np.allclose(points['points'][0]['position'], board_point, atol=0.002)
    plane, _ = run(armed, 'parol6_pixel_to_position', frame_id=value['frame_id'], pixels=[[u, v]], plane_z=0.004)
    assert np.allclose(plane['points'][0]['position'], board_point, atol=0.002)


def test_reset_logs_the_episode_where_the_agent_cannot_see_it(armed):
    first = armed.env.instruction
    value, _ = run(armed, 'parol6_reset')
    assert value['episode'] == 2 and 'seed' not in value and 'seed' not in armed.status()
    records = [json.loads(line) for line in (armed.config.root/'sim-episodes.jsonl').read_text().splitlines()]
    assert records[0]['episode'] == 1 and records[0]['seed_bank'] == 'dev' and records[0]['ended_by'] == 'reset'
    assert 'goal_met' in records[0]['final']
    dev = json.loads((REPO/'configs'/'seed_banks.json').read_text())['dev']
    assert records[0]['seed'] in dev
    assert isinstance(first, str) and first.startswith('Move the pawn')


def test_rgb_only_has_no_depth(artifact_root):
    backend = make(artifact_root, profile='rgb-only')
    try:
        value, _ = run(backend, 'parol6_observe')
        with pytest.raises(ValueError, match='plane_z'):
            run(backend, 'parol6_pixel_to_position', frame_id=value['frame_id'], pixels=[[320, 180]])
    finally:
        backend.close()


def test_unknown_arguments_are_refused_by_name(armed):
    with pytest.raises(ValueError, match=r"does not take \['speed'\]"):
        armed.validate('parol6_move_pose', {'position': [0, 0, 0], 'speed': 2})
    with pytest.raises(ValueError, match=r"needs \['position'\]"):
        armed.validate('parol6_move_pose', {'relative': True})
