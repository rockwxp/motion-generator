"""Play retargeted npz motions on the robot next to their source BVH, in SOMA's Newton viewer.

    python tools/view_motion.py squat_001__A359 wave_R_001__A428
    python tools/view_motion.py --names-file names.txt
    python tools/view_motion.py --fastest 50                # the 50 motions with the highest max joint speed
    python tools/view_motion.py --fastest 50 --grid 9       # 9 motions at once in a 3 x 3 grid
    python tools/view_motion.py --npz path/to/motion.npz

With --grid N, N motions play together, each starting at the centre of its grid cell; Prev / Next
switch a page of N. All motions share one clock and each loops at its own length.
"Jump to max speed" goes to the frame with the largest joint speed of the selected motion.
Reads only; nothing is written.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_generator import REPO_ROOT, bones_seed, motion_format, retarget  # noqa: E402

HUMAN_COLOR = (235 / 255, 245 / 255, 112 / 255)


def fastest(index_path, count):
    records = [r for r in retarget.read_jsonl(index_path) if r['status'] == 'ok']
    records.sort(key=lambda r: r['stats']['max_joint_speed_rad_s'], reverse=True)
    return [r['name'] for r in records[:count]]


def grid_cells(count, spacing):
    """xy centres of a near-square grid, row by row, centred on the origin."""
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    return [np.array([(c - (cols - 1) / 2) * spacing, ((rows - 1) / 2 - r) * spacing, 0.0])
            for r in range(rows) for c in range(cols)][:count]


class Slot:
    """One motion shown in one grid cell."""

    def __init__(self, path, robot_joint_names, dataset, skeleton):
        import soma_retargeter.io.bvh as bvh_utils

        self.path = path
        self.motion = motion_format.load(path)
        self.metadata = json.loads(str(self.motion['metadata_json']))
        names = [str(n) for n in self.motion['joint_names']]
        if sorted(names) != sorted(robot_joint_names):
            raise ValueError(f'{path.name}: joint names do not match the robot model.')
        self.joint_columns = [names.index(n) for n in robot_joint_names]
        self.duration = float(self.motion['timestamps'][-1])
        self.skeleton, self.animation = skeleton, None
        bvh = dataset / bones_seed.BVH_DIR / f'{path.stem}.bvh'
        if bvh.is_file():
            self.skeleton, self.animation = bvh_utils.load_bvh(str(bvh), skeleton)
            self.duration = max(self.duration, self.animation.num_frames / self.animation.sample_rate)
        else:
            print(f'[view_motion] No source BVH at {bvh}; showing the robot only.', flush=True)

    @property
    def stats(self):
        return self.metadata.get('retarget', {}).get('stats', {})

    def local_time(self, playback_time, loop):
        if loop and self.duration > 0:
            return playback_time % self.duration
        return min(playback_time, self.duration)


class MotionViewer:
    def __init__(self, viewer, robot, npz_paths, dataset, grid=1, spacing=3.0, side_by_side=False):
        import newton
        import warp as wp
        from soma_retargeter.robotics import robot_registry
        from soma_retargeter.utils.space_conversion_utils import SpaceConverter, get_facing_direction_type_from_str
        import soma_retargeter.pipelines.utils as pipeline_utils
        from soma_retargeter.utils import newton_utils

        self.newton, self.wp = newton, wp
        self.viewer = viewer
        self.npz_paths = npz_paths
        self.dataset = dataset
        self.grid = max(1, min(grid, len(npz_paths)))
        self.cells = grid_cells(self.grid, spacing)
        settings = json.loads((retarget.ROBOTS_ROOT / robot / retarget.SETTINGS_NAME).read_text())
        robot_registry.register_robots_path(str(retarget.ROBOTS_ROOT))
        robot_type = retarget.robot_inputs(robot)[0]
        facing = get_facing_direction_type_from_str(settings['source_facing_direction'])
        self.source_offset = SpaceConverter(facing).transform(wp.transform_identity())

        robot_builder = pipeline_utils.create_robot_builder(robot_type)
        revolute = [i for i, t in enumerate(robot_builder.joint_type) if int(t) == int(newton.JointType.REVOLUTE)]
        self.robot_joint_names = [newton_utils.get_name_from_label(robot_builder.joint_label[i]) for i in revolute]
        self.robot_joint_q_start = np.array([int(robot_builder.joint_q_start[i]) for i in revolute])
        self.robot_coords = robot_builder.joint_coord_count
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for _ in range(self.grid):
            builder.add_world(robot_builder, wp.transform_identity())
        self.model = builder.finalize()
        self.state = self.model.state()
        self.joint_q = self.model.joint_q.numpy()
        viewer.set_model(self.model)
        viewer.set_world_offsets([0, 0, 0])
        viewer.register_ui_callback(self.gui, position='free')

        self.skeleton = None
        self.mesh_renderer = None
        self.show_human = True
        self.side_by_side = side_by_side
        self.playing, self.speed, self.loop = True, 1.0, True
        self.page = 0
        self.selected = 0
        self.load_page(0)

    # ------------------------------------------------------------------ data

    @property
    def pages(self):
        return math.ceil(len(self.npz_paths) / self.grid)

    def load_page(self, page):
        import soma_retargeter.pipelines.utils as pipeline_utils
        from soma_retargeter.animation.skeleton import SkeletonInstance
        from soma_retargeter.renderers.mesh_renderer import SkeletalMeshRenderer

        self.page = page % self.pages
        paths = self.npz_paths[self.page * self.grid:(self.page + 1) * self.grid]
        if self.mesh_renderer is not None:
            self.mesh_renderer.clear(self.viewer)
        self.slots = []
        for path in paths:
            slot = Slot(path, self.robot_joint_names, self.dataset, self.skeleton)
            self.skeleton = slot.skeleton
            self.slots.append(slot)
        if self.mesh_renderer is None and self.skeleton is not None:
            mesh = pipeline_utils.get_source_model_mesh(pipeline_utils.SourceType.SOMA, self.skeleton)
            self.mesh_renderer = SkeletalMeshRenderer(mesh)
        for slot, cell in zip(self.slots, self.cells):
            # Shift each motion so its robot starts at the cell centre; the human gets the same shift.
            start = slot.motion['root_pos'][0]
            slot.shift = cell - np.array([start[0], start[1], 0.0])
            if slot.animation is not None:
                xform = self.wp.mul(self.wp.transform(self.wp.vec3(*slot.shift), self.wp.quat_identity()),
                                    self.source_offset)
                slot.human = SkeletonInstance(self.skeleton, HUMAN_COLOR, xform)
        self.selected = min(self.selected, len(self.slots) - 1)
        self.playback_time = 0.0

    @property
    def duration(self):
        return max(slot.duration for slot in self.slots)

    # ------------------------------------------------------------------ frame

    def update(self, dt):
        if self.playing:
            self.playback_time += dt * self.speed
            if self.loop and self.duration > 0:
                self.playback_time %= self.duration
        self.playback_time = min(max(self.playback_time, 0.0), self.duration)

        robot_shift = np.array([0.0, 1.0, 0.0]) if self.side_by_side else np.zeros(3)
        for world in range(self.grid):
            base = world * self.robot_coords
            if world >= len(self.slots):  # empty cell on the last page: park the robot far below
                self.joint_q[base:base + 3] = [0.0, 0.0, -100.0]
                continue
            slot = self.slots[world]
            t = slot.local_time(self.playback_time, self.loop)
            root_pos, root_quat_wxyz, joint_pos = retarget.sample(slot.motion, t)
            self.joint_q[base:base + 3] = root_pos + slot.shift + robot_shift
            self.joint_q[base + 3:base + 7] = root_quat_wxyz[[1, 2, 3, 0]]  # Newton stores xyzw
            self.joint_q[base + self.robot_joint_q_start] = joint_pos[slot.joint_columns]
            if slot.animation is not None:
                slot.human.set_local_transforms(slot.animation.sample(t))
        self.model.joint_q.assign(self.joint_q)
        self.newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state, None)

    def render(self, wall_time):
        self.viewer.begin_frame(wall_time)
        if self.show_human and self.mesh_renderer is not None:
            for i, slot in enumerate(self.slots):
                if slot.animation is not None:
                    self.mesh_renderer.draw(self.viewer, slot.human, slot.human.color, i)
        self.viewer.log_state(self.state)
        self.viewer.end_frame()

    def run(self):
        last = start = time.perf_counter()
        while self.viewer.is_running():
            now = time.perf_counter()
            self.update(now - last)
            last = now
            self.render(now - start)
        self.viewer.close()

    # ------------------------------------------------------------------ UI

    def gui(self, ui):
        ui.set_next_window_pos(ui.ImVec2(10, 10), ui.Cond_.first_use_ever)
        ui.set_next_window_size(ui.ImVec2(480, 0), ui.Cond_.first_use_ever)
        ui.begin('Motion')
        first = self.page * self.grid
        ui.text(f'page {self.page + 1} / {self.pages}   motions {first + 1}-{first + len(self.slots)} '
                f'of {len(self.npz_paths)}   {ui.get_io().framerate:.0f} fps')
        if ui.button('Prev'):
            self.load_page(self.page - 1)
        ui.same_line()
        if ui.button('Next'):
            self.load_page(self.page + 1)
        if self.grid > 1:
            ui.text('Grid cells, row by row from the top left:')
            for i, slot in enumerate(self.slots):
                if ui.selectable(f'{i + 1:2d}  {slot.path.stem}', i == self.selected)[0]:
                    self.selected = i
        slot = self.slots[self.selected]
        ui.separator()
        ui.text(slot.path.stem)
        description = slot.metadata.get('source', {}).get('content_natural_desc_1')
        if description:
            ui.text_wrapped(description)
        stats = slot.stats
        if stats:
            ui.text(f"max joint speed {stats['max_joint_speed_rad_s']:.1f} rad/s  "
                    f"{stats['max_joint_speed_joint']}  frame {stats['max_joint_speed_frame']}")
            if ui.button('Jump to max speed'):
                self.playback_time = float(slot.motion['timestamps'][stats['max_joint_speed_frame']])
                self.playing = False
        ui.separator()
        _, self.playback_time = ui.slider_float('Time (s)', self.playback_time, 0.0, self.duration, '%.2f')
        if ui.button('Pause' if self.playing else 'Play'):
            self.playing = not self.playing
        ui.same_line()
        if ui.button('-1 frame'):
            self.step_frame(-1)
        ui.same_line()
        if ui.button('+1 frame'):
            self.step_frame(1)
        ui.same_line()
        _, self.loop = ui.checkbox('Loop', self.loop)
        _, self.speed = ui.slider_float('Speed', self.speed, 0.05, 2.0, '%.2f')
        ui.separator()
        changed, self.show_human = ui.checkbox('Show source human', self.show_human)
        if changed and not self.show_human and self.mesh_renderer is not None:
            self.mesh_renderer.clear(self.viewer)
        _, self.side_by_side = ui.checkbox('Robot beside human (+1 m in y)', self.side_by_side)
        ui.end()

    def step_frame(self, direction):
        """Step the shared clock by one npz frame of the selected motion."""
        self.playing = False
        times = self.slots[self.selected].motion['timestamps']
        frame = int(np.argmin(np.abs(times - self.playback_time))) + direction
        self.playback_time = float(times[int(np.clip(frame, 0, len(times) - 1))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help='Motion names (npz file stems).')
    parser.add_argument('--robot', default='g1_23dof', help='Folder name under robots/.')
    parser.add_argument('--dataset', type=Path, default=bones_seed.DEFAULT_FOLDER, help='BONES-SEED folder.')
    parser.add_argument('--out', type=Path, help='Retarget output folder (default motions/retarget/<robot>).')
    parser.add_argument('--names-file', type=Path, help='Text file with one motion name per line.')
    parser.add_argument('--fastest', type=int, help='Add the N motions with the highest max joint speed.')
    parser.add_argument('--npz', type=Path, nargs='+', default=[], help='npz files given by path.')
    parser.add_argument('--grid', type=int, default=1, help='Motions shown at once (default 1).')
    parser.add_argument('--spacing', type=float, default=3.0, help='Grid cell size in metres.')
    parser.add_argument('--side-by-side', action='store_true', help='Start with the robot 1 m beside the human.')
    args = parser.parse_args()

    out = args.out or REPO_ROOT / 'motions/retarget' / args.robot
    names = list(args.names)
    if args.names_file:
        names += [line.strip() for line in args.names_file.read_text().splitlines() if line.strip()]
    if args.fastest:
        names += fastest(out / retarget.OUT_INDEX_NAME, args.fastest)
    paths = [out / retarget.NPZ_DIR / f'{name}.npz' for name in names] + list(args.npz)
    if not paths:
        parser.error('Give motion names, --names-file, --fastest or --npz.')
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f'Missing npz files: {missing[:10]}')

    import newton.viewer
    import warp as wp
    viewer = newton.viewer.ViewerGL(vsync=True)
    viewer.hide_loading_splash()
    with wp.ScopedDevice('cuda:0' if wp.is_cuda_available() else 'cpu'):
        MotionViewer(viewer, args.robot, paths, args.dataset, args.grid, args.spacing, args.side_by_side).run()


if __name__ == '__main__':
    main()
