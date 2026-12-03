"""The robot motion npz format. This module is the single definition of the training data format.

Units: meters, radians, seconds. World frame: right-handed, X forward, Z up.

| Field          | Shape  | Meaning                                              |
| -------------- | ------ | ---------------------------------------------------- |
| format_version | ()     | int; equals FORMAT_VERSION                           |
| timestamps     | (T,)   | seconds, strictly increasing, T >= 2                 |
| root_pos       | (T, 3) | pelvis position in world                             |
| root_quat      | (T, 4) | pelvis orientation, unit quaternion, w x y z order   |
| joint_pos      | (T, J) | joint angles, ordered as joint_names                 |
| joint_names    | (J,)   | robot actuated joint names, unique                   |
| metadata_json  | ()     | JSON object string: source, robot, software versions |

Bump FORMAT_VERSION on any change to fields, shapes, units or meaning.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
FIELDS = ('format_version', 'timestamps', 'root_pos', 'root_quat', 'joint_pos', 'joint_names', 'metadata_json')
QUAT_NORM_TOLERANCE = 1e-4


def make_motion(timestamps, root_pos, root_quat, joint_pos, joint_names, metadata):
    """Build a validated motion dict from arrays and a metadata dict."""
    motion = {
        'format_version': np.asarray(FORMAT_VERSION, dtype=np.int64),
        'timestamps': np.asarray(timestamps, dtype=np.float64),
        'root_pos': np.asarray(root_pos, dtype=np.float64),
        'root_quat': np.asarray(root_quat, dtype=np.float64),
        'joint_pos': np.asarray(joint_pos, dtype=np.float64),
        'joint_names': np.asarray(joint_names, dtype=np.str_),
        'metadata_json': np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    validate(motion)
    return motion


def validate(motion):
    """Raise ValueError if `motion` does not follow the format exactly."""
    if set(motion) != set(FIELDS):
        raise ValueError(f'Fields must be exactly {FIELDS}; got {sorted(motion)}.')
    version = np.asarray(motion['format_version'])
    if version.shape != () or not np.issubdtype(version.dtype, np.integer) or int(version) != FORMAT_VERSION:
        raise ValueError(f'format_version must be the integer {FORMAT_VERSION}.')
    t = np.asarray(motion['timestamps'])
    names = np.asarray(motion['joint_names'])
    if t.ndim != 1 or len(t) < 2:
        raise ValueError('timestamps must be 1-D with at least two frames.')
    if names.ndim != 1 or names.dtype.kind != 'U' or len(names) == 0 or len(set(names.tolist())) != len(names):
        raise ValueError('joint_names must be a non-empty 1-D array of unique strings.')
    n, j = len(t), len(names)
    for key, shape in [('root_pos', (n, 3)), ('root_quat', (n, 4)), ('joint_pos', (n, j))]:
        value = np.asarray(motion[key])
        if value.shape != shape or not np.issubdtype(value.dtype, np.floating):
            raise ValueError(f'{key} must be a float array of shape {shape}; got {value.dtype} {value.shape}.')
    for key in ['timestamps', 'root_pos', 'root_quat', 'joint_pos']:
        if not np.isfinite(motion[key]).all():
            raise ValueError(f'{key} contains non-finite values.')
    if np.any(np.diff(t) <= 0):
        raise ValueError('timestamps must increase strictly.')
    norm_error = np.abs(np.linalg.norm(motion['root_quat'], axis=1) - 1)
    if norm_error.max() > QUAT_NORM_TOLERANCE:
        raise ValueError('root_quat must be unit quaternions.')
    metadata = json.loads(str(motion['metadata_json']))
    if not isinstance(metadata, dict):
        raise ValueError('metadata_json must encode a JSON object.')


def save(path, motion):
    """Validate, write atomically, read back and compare. Never overwrites an existing file."""
    path = Path(path)
    validate(motion)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **motion)
        saved = load(temporary)
        for key in FIELDS:
            if not np.array_equal(saved[key], motion[key]):
                raise ValueError(f'Read-back mismatch: {key}')
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path):
    """Load and validate a motion npz; returns a dict of numpy arrays."""
    with np.load(path, allow_pickle=False) as archive:
        motion = {key: archive[key] for key in archive.files}
    validate(motion)
    return motion
