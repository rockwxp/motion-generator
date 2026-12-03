"""Retarget BONES-SEED BVH motions to a robot with NVIDIA SOMA and write motion_format npz files.

Robot inputs live in robots/<robot>/: manifest.json and configs/ (SOMA, made with Robot Configurator)
and retarget.json (source facing direction, output frame rate). Nothing here is specific to one robot.

Output folder layout:

    <out>/
    ├── index.jsonl      one line per processed motion and run: status ok | rejected | failed, reason, stats
    └── npz/<name>.npz   accepted motions only

Only invalid numbers are rejected (non-finite values, non-unit root quaternions). Everything else,
such as ground contact or fast joints, is left to the training stage; the max joint speed is recorded
so it can filter without re-running.

Re-running is safe: valid existing npz files and motions rejected with the same inputs are skipped,
and existing files are never overwritten.

SOMA, Warp and Newton are imported lazily so the pure-numpy parts can be tested offline.
"""
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

from motion_generator import REPO_ROOT, bones_seed, motion_format

ROBOTS_ROOT = REPO_ROOT / 'robots'
SETTINGS_NAME = 'retarget.json'
OUT_INDEX_NAME = 'index.jsonl'
NPZ_DIR = 'npz'
SOURCE_METADATA_FIELDS = ('content_natural_desc_1', 'category', 'content_body_position',
                          'content_type_of_movement', 'is_mirror', 'actor_height_cm')
QUAT_NORM_TOLERANCE = 1e-3  # on SOMA's float32 output, before resampling renormalizes


# ---------------------------------------------------------------------------- pure numpy

def xyzw_to_wxyz(quat):
    return np.asarray(quat)[..., [3, 0, 1, 2]]


def continuous_quaternions(quat):
    """Flip signs so consecutive quaternions have a non-negative dot product (q and -q are equal)."""
    quat = np.array(quat, dtype=np.float64)
    dots = np.einsum('ij,ij->i', quat[1:], quat[:-1])
    flips = np.concatenate([[1.0], np.cumprod(np.where(dots < 0, -1.0, 1.0))])
    return quat * flips[:, None]


def slerp(q0, q1, alpha):
    """Row-wise spherical interpolation between unit quaternions (any component order)."""
    q0, q1 = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)[:, None]
    dot = np.einsum('ij,ij->i', q0, q1)[:, None]
    q1 = np.where(dot < 0, -q1, q1)
    theta = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-6
    safe = np.where(small, 1.0, sin_theta)
    w0 = np.where(small, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / safe)
    w1 = np.where(small, alpha, np.sin(alpha * theta) / safe)
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def output_times(num_frames, source_fps, output_fps):
    """Output timestamps as in BeyondMimic's csv_to_npz.py: arange(0, duration, 1 / output_fps)."""
    return np.arange(0.0, (num_frames - 1) / source_fps, 1.0 / output_fps)


def resample(root_pos, root_quat_wxyz, joint_pos, source_fps, output_fps):
    """Resample a motion: linear for positions and joint angles, slerp for the root quaternion."""
    n = len(root_pos)
    times = output_times(n, source_fps, output_fps)
    x = times * source_fps
    i0 = np.minimum(np.floor(x).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    a = x - i0
    lerp = lambda v: v[i0] * (1.0 - a[:, None]) + v[i1] * a[:, None]  # noqa: E731
    quat = continuous_quaternions(slerp(root_quat_wxyz[i0], root_quat_wxyz[i1], a))
    return times, lerp(np.asarray(root_pos, np.float64)), quat, lerp(np.asarray(joint_pos, np.float64))


def sample(motion, time):
    """One frame of a motion_format motion at `time` seconds (clamped): root_pos, root_quat wxyz, joint_pos."""
    times = motion['timestamps']
    t = float(np.clip(time, times[0], times[-1]))
    i0 = min(int(np.searchsorted(times, t, side='right')) - 1, len(times) - 2) if len(times) > 1 else 0
    i1 = min(i0 + 1, len(times) - 1)
    a = (t - times[i0]) / (times[i1] - times[i0]) if i1 != i0 else 0.0
    lerp = lambda v: v[i0] * (1.0 - a) + v[i1] * a  # noqa: E731
    quat = slerp(motion['root_quat'][[i0]], motion['root_quat'][[i1]], [a])[0]
    return lerp(motion['root_pos']), quat, lerp(motion['joint_pos'])


def rejection_reasons(raw_root_quat, arrays):
    """Reasons to reject a motion; empty means accepted. Only invalid numbers are rejected."""
    reasons = []
    if not all(np.isfinite(v).all() for v in arrays):
        reasons.append('non-finite values')
    norm_error = np.abs(np.linalg.norm(raw_root_quat, axis=1) - 1.0)
    if not np.isfinite(norm_error).all() or norm_error.max() > QUAT_NORM_TOLERANCE:
        reasons.append('root quaternion is not unit length')
    return reasons


def motion_stats(times, joint_pos, joint_names):
    """Recorded, never used to reject: the largest frame-to-frame joint speed and where it occurs."""
    speed = np.abs(np.diff(joint_pos, axis=0)) / np.diff(times)[:, None]
    frame, joint = np.unravel_index(int(np.argmax(speed)), speed.shape)
    return {'frames': int(len(times)), 'max_joint_speed_rad_s': float(speed[frame, joint]),
            'max_joint_speed_joint': str(joint_names[joint]), 'max_joint_speed_frame': int(frame)}


# ---------------------------------------------------------------------------- inputs and bookkeeping

def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_entries(dataset_folder, names=None, limit=None):
    """Dataset index entries, optionally filtered by motion name and truncated to the first `limit`."""
    entries = read_jsonl(Path(dataset_folder) / bones_seed.INDEX_NAME)
    for entry in entries:
        entry['name'] = Path(entry['path']).stem
    if names is not None:
        wanted = set(names)
        entries = [e for e in entries if e['name'] in wanted]
        missing = wanted - {e['name'] for e in entries}
        if missing:
            raise ValueError(f'Not in the dataset index: {sorted(missing)[:10]}')
    return entries[:limit] if limit is not None else entries


def read_source_metadata(dataset_folder):
    """Per-motion rows of the official metadata CSV, keyed by file stem."""
    import csv
    with (Path(dataset_folder) / bones_seed.METADATA_NAME).open(newline='') as stream:
        return {row['filename']: row for row in csv.DictReader(stream)}


def installed_soma():
    dist = importlib.metadata.distribution('soma_retargeter')
    commit = json.loads(dist.read_text('direct_url.json'))['vcs_info']['commit_id']
    return {'version': dist.version, 'commit': commit}


def robot_inputs(robot):
    """Files that define the robot retarget, with their sha256, and one combined hash."""
    folder = ROBOTS_ROOT / robot
    manifest = json.loads((folder / 'manifest.json').read_text())
    retargeter = manifest['retarget_configs']['soma']
    config = json.loads((folder / retargeter).read_text())
    files = ['manifest.json', manifest['desc']['xml_path'], retargeter,
             config['human_robot_scaler_config'], config['post_processing']['robot_config'], SETTINGS_NAME]
    hashes = {name: bones_seed.sha256_file(folder / name) for name in files}
    combined = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return manifest['name'], hashes, combined


def existing_npz_is_valid(path, source_sha256, config_sha256):
    try:
        metadata = json.loads(str(motion_format.load(path)['metadata_json']))
    except Exception:  # noqa: BLE001 - any unreadable file counts as invalid
        return False
    return (metadata.get('source', {}).get('sha256') == source_sha256
            and metadata.get('robot', {}).get('config_sha256') == config_sha256)


def plan(entries, out, config_sha256):
    """Split entries into work to do, finished names (valid npz, or rejected with same inputs) and
    names whose existing npz does not match the current inputs (left untouched)."""
    latest = {r['name']: r for r in read_jsonl(Path(out) / OUT_INDEX_NAME)}
    todo, done, blocked = [], [], []
    for entry in entries:
        npz = Path(out) / NPZ_DIR / f"{entry['name']}.npz"
        if npz.exists():
            (done if existing_npz_is_valid(npz, entry['sha256'], config_sha256) else blocked).append(entry['name'])
            continue
        record = latest.get(entry['name'])
        if (record and record['status'] == 'rejected' and record.get('source_sha256') == entry['sha256']
                and record.get('config_sha256') == config_sha256):
            done.append(entry['name'])
            continue
        todo.append(entry)
    return todo, done, blocked


# ---------------------------------------------------------------------------- BVH loading in CPU workers

_WORKER = {}


def _worker_init(reference_bvh):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # keep workers off the GPU
    import soma_retargeter.io.bvh as bvh_utils
    _WORKER['bvh'] = bvh_utils
    _WORKER['skeleton'], _ = bvh_utils.BVHImporter().create_skeleton(reference_bvh)


def _load_bvh(path):
    """Parse one BVH conformed to the reference skeleton; returns (local transforms, fps, error)."""
    try:
        bvh_utils = _WORKER['bvh']
        importer = bvh_utils.BVHImporter()
        skeleton, root = importer.create_skeleton(str(path))
        animation = bvh_utils.create_animation_buffer_for_skeleton(
            importer.create_animation(root, skeleton), _WORKER['skeleton'])
        return animation.local_transforms, float(animation.sample_rate), None
    except Exception:  # noqa: BLE001 - reported per motion
        return None, None, traceback.format_exc(limit=3)


# ---------------------------------------------------------------------------- SOMA runner

class Retargeter:
    """Batched SOMA retargeting for one robot, following SOMA's batched_retargeting()."""

    def __init__(self, robot):
        os.environ.setdefault('TQDM_DISABLE', '1')
        import warp as wp
        from soma_retargeter.robotics import robot_registry
        from soma_retargeter.utils.space_conversion_utils import SpaceConverter, get_facing_direction_type_from_str

        self.wp = wp
        self.robot = robot
        self.settings = json.loads((ROBOTS_ROOT / robot / SETTINGS_NAME).read_text())
        self.robot_type, self.input_hashes, self.config_sha256 = robot_inputs(robot)
        robot_registry.register_robots_path(str(ROBOTS_ROOT))
        facing = get_facing_direction_type_from_str(self.settings['source_facing_direction'])
        self.source_offset = SpaceConverter(facing).transform(wp.transform_identity())
        self.pipeline = None

    def setup(self, reference_bvh):
        """Build the SOMA pipeline; all BVHs share the reference skeleton. Reads joint names from the model."""
        import newton
        import soma_retargeter.io.bvh as bvh_utils
        import soma_retargeter.pipelines.soma_retargeting_pipeline as soma_pipeline
        from soma_retargeter.utils import newton_utils

        self.skeleton, _ = bvh_utils.BVHImporter().create_skeleton(str(reference_bvh))
        self.pipeline = soma_pipeline.SomaRetargetingPipeline(self.skeleton, 'soma', self.robot_type)
        builder = self.pipeline.robot_builder
        types = [int(t) for t in builder.joint_type]
        free = [i for i, t in enumerate(types) if t == int(newton.JointType.FREE)]
        joints = [i for i, t in enumerate(types) if t == int(newton.JointType.REVOLUTE)]
        if (len(free) != 1 or builder.joint_q_start[free[0]] != 0
                or [builder.joint_q_start[i] for i in joints] != list(range(7, 7 + len(joints)))
                or builder.joint_coord_count != 7 + len(joints)):
            raise ValueError('Expected a free root joint (7 coords) followed only by revolute joints.')
        self.joint_names = [newton_utils.get_name_from_label(builder.joint_label[i]) for i in joints]

    def solve(self, local_transforms_list, sample_rates):
        """Run SOMA on one batch; returns raw (T, 7 + J) joint_q arrays at the source rate (xyzw root)."""
        from soma_retargeter.animation.animation_buffer import AnimationBuffer
        buffers = [AnimationBuffer(self.skeleton, len(lt), rate, lt)
                   for lt, rate in zip(local_transforms_list, sample_rates)]
        self.pipeline.clear()
        self.pipeline.add_input_motions(buffers, [self.source_offset] * len(buffers), True)
        return [np.asarray(b.data, dtype=np.float64) for b in self.pipeline.execute()]

    def convert(self, raw, source_fps):
        """Raw SOMA output to (times, root_pos, root_quat wxyz, joint_pos) at the output rate."""
        quat = continuous_quaternions(xyzw_to_wxyz(raw[:, 3:7]))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        return resample(raw[:, :3], quat, raw[:, 7:], source_fps, self.settings['output_fps'])

    def metadata(self, entry, source_row, source_fps, stats):
        import newton
        import warp
        return {
            'source': {
                'dataset': bones_seed.DATASET, 'revision': bones_seed.REVISION,
                'path': entry['path'], 'sha256': entry['sha256'], 'archive_member': entry['archive_member'],
                'fps': source_fps,
                **{key: source_row.get(key) for key in SOURCE_METADATA_FIELDS},
            },
            'robot': {'name': self.robot, 'input_sha256': self.input_hashes, 'config_sha256': self.config_sha256},
            'software': {'soma_retargeter': installed_soma(), 'newton': newton.__version__, 'warp': warp.__version__},
            'retarget': {'output_fps': self.settings['output_fps'], 'stats': stats},
        }


# ---------------------------------------------------------------------------- batch driver

def batches_by_length(entries, source_rows, batch_size):
    """Group motions of similar length so a batch does not wait on one long clip."""
    length = lambda e: int(source_rows.get(e['name'], {}).get('move_duration_frames') or 0)  # noqa: E731
    ordered = sorted(entries, key=length)
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]


def run(entries, out, robot='g1_23dof', dataset_folder=bones_seed.DEFAULT_FOLDER,
        batch_size=128, workers=12, log=print):
    """Retarget `entries` into `out`; returns a dict of counts and timing."""
    out = Path(out)
    started = time.time()
    retargeter = Retargeter(robot)
    todo, done, blocked = plan(entries, out, retargeter.config_sha256)
    counts = {'total': len(entries), 'skipped': len(done), 'blocked': len(blocked),
              'ok': 0, 'rejected': 0, 'failed': 0}
    if blocked:
        log(f'{len(blocked)} existing npz files do not match the current inputs and are left untouched, '
            f'e.g. {blocked[:3]}')
    if not todo:
        return {**counts, 'seconds': time.time() - started}

    source_rows = read_source_metadata(dataset_folder)
    reference = str(Path(dataset_folder) / todo[0]['path'])
    retargeter.setup(reference)
    out.mkdir(parents=True, exist_ok=True)
    index = (out / OUT_INDEX_NAME).open('a')
    index_lock = threading.Lock()
    writes = Queue(maxsize=4 * batch_size)

    def record(entry, status, reason=None, stats=None):
        line = json.dumps({
            'name': entry['name'], 'status': status, 'reason': reason, 'source_sha256': entry['sha256'],
            'config_sha256': retargeter.config_sha256, 'stats': stats,
            'time': time.strftime('%Y-%m-%dT%H:%M:%S')})
        with index_lock:
            counts[status] += 1
            index.write(line + '\n')

    def writer():
        # 'ok' is recorded only after the npz is written and read back.
        while (item := writes.get()) is not None:
            entry, motion, stats = item
            try:
                motion_format.save(out / NPZ_DIR / f"{entry['name']}.npz", motion)
                record(entry, 'ok', None, stats)
            except Exception:  # noqa: BLE001 - recorded, run continues
                record(entry, 'failed', f'write: {traceback.format_exc(limit=3)}')

    write_thread = threading.Thread(target=writer, daemon=True)
    write_thread.start()

    batches = batches_by_length(todo, source_rows, batch_size)
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker_init, initargs=(reference,)) as pool:
        load = lambda batch: [pool.submit(_load_bvh, Path(dataset_folder) / e['path']) for e in batch]  # noqa: E731
        pending = load(batches[0])
        for number, batch in enumerate(batches):
            loaded = [future.result() for future in pending]
            pending = load(batches[number + 1]) if number + 1 < len(batches) else []  # parse while GPU works
            batch_start = time.time()
            ready = []
            for entry, (transforms, rate, error) in zip(batch, loaded):
                if error:
                    record(entry, 'failed', f'BVH load: {error}')
                else:
                    ready.append((entry, transforms, rate))
            for (entry, _, rate), raw in zip(ready, solve_isolating_failures(retargeter, ready, record)):
                if raw is not None:
                    export(retargeter, entry, raw, rate, source_rows, record, writes)
            with index_lock:
                index.flush()
            log(f'batch {number + 1}/{len(batches)}: {len(batch)} motions in {time.time() - batch_start:.1f}s; '
                f"ok {counts['ok']} rejected {counts['rejected']} failed {counts['failed']}")
    writes.put(None)
    write_thread.join()
    index.close()
    return {**counts, 'seconds': time.time() - started}


def export(retargeter, entry, raw, rate, source_rows, record, writes):
    """Convert one SOMA result and queue it for writing, or record why it is rejected or failed."""
    try:
        times, root_pos, root_quat, joint_pos = arrays = retargeter.convert(raw, rate)
        reasons = rejection_reasons(raw[:, 3:7], (raw,) + arrays)
        if reasons:
            record(entry, 'rejected', '; '.join(reasons))
            return
        stats = motion_stats(times, joint_pos, retargeter.joint_names)
        metadata = retargeter.metadata(entry, source_rows.get(entry['name'], {}), rate, stats)
        writes.put((entry, motion_format.make_motion(*arrays, retargeter.joint_names, metadata), stats))
    except Exception:  # noqa: BLE001 - recorded, run continues
        record(entry, 'failed', traceback.format_exc(limit=3))


def solve_isolating_failures(retargeter, ready, record):
    """Solve a batch; if it fails, retry each motion alone so one bad clip does not sink the batch."""
    if not ready:
        return []
    try:
        return retargeter.solve([r[1] for r in ready], [r[2] for r in ready])
    except Exception:  # noqa: BLE001
        if len(ready) == 1:
            record(ready[0][0], 'failed', f'SOMA: {traceback.format_exc(limit=3)}')
            return [None]
        return [solve_isolating_failures(retargeter, [r], record)[0] for r in ready]
