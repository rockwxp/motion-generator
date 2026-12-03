"""Play retargeted npz motions on the robot next to their source BVH, in SOMA's Newton viewer.

    python tools/view_motion.py squat_001__A359 wave_R_001__A428
    python tools/view_motion.py --names-file names.txt
    python tools/view_motion.py --fastest 50          # the 50 motions with the highest max joint speed
    python tools/view_motion.py --npz path/to/motion.npz

Prev / Next switch motions. "Jump to max speed" goes to the frame with the largest joint speed.
Reads only; nothing is written.
"""
import argparse
import json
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


class MotionViewer:
    def __init__(self, viewer, robot, npz_paths, dataset):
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
        settings = json.loads((retarget.ROBOTS_ROOT / robot / retarget.SETTINGS_NAME).read_text())
        robot_registry.register_robots_path(str(retarget.ROBOTS_ROOT))
        robot_type = retarget.robot_inputs(robot)[0]
        facing = get_facing_direction_type_from_str(settings['source_facing_direction'])
        self.source_offset = SpaceConverter(facing).transform(wp.transform_identity())

        robot_builder = pipeline_utils.create_robot_builder(robot_type)
        revolute = [i for i, t in enumerate(robot_builder.joint_type) if int(t) == int(newton.JointType.REVOLUTE)]
        self.robot_joint_names = [newton_utils.get_name_from_label(robot_builder.joint_label[i]) for i in revolute]
        self.robot_joint_q_start = [int(robot_builder.joint_q_start[i]) for i in revolute]
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.add_world(robot_builder, wp.transform_identity())
        self.model = builder.finalize()
        self.state = self.model.state()
        self.joint_q = self.model.joint_q.numpy()
        viewer.set_model(self.model)
        viewer.register_ui_callback(self.gui, position='free')

        self.skeleton = None
        self.mesh_renderer = None
        self.show_human = True
        self.side_by_side = False
        self.playing, self.speed, self.loop = True, 1.0, True
        self.index = 0
        self.load(0)

    # ------------------------------------------------------------------ data

    def load(self, index):
        import soma_retargeter.io.bvh as bvh_utils
        import soma_retargeter.pipelines.utils as pipeline_utils
        from soma_retargeter.animation.skeleton import SkeletonInstance
        from soma_retargeter.renderers.mesh_renderer import SkeletalMeshRenderer

        self.index = index % len(self.npz_paths)
        path = self.npz_paths[self.index]
        self.motion = motion_format.load(path)
        self.metadata = json.loads(str(self.motion['metadata_json']))
        names = [str(n) for n in self.motion['joint_names']]
        if sorted(names) != sorted(self.robot_joint_names):
            raise ValueError(f'{path.name}: joint names do not match the robot model.')
        self.joint_columns = [names.index(n) for n in self.robot_joint_names]

        bvh = self.dataset / bones_seed.BVH_DIR / f'{path.stem}.bvh'
        self.animation = None
        if bvh.is_file():
            if self.mesh_renderer is not None:
                self.mesh_renderer.clear(self.viewer)
            self.skeleton, self.animation = bvh_utils.load_bvh(str(bvh), self.skeleton)
            if self.mesh_renderer is None:
                mesh = pipeline_utils.get_source_model_mesh(pipeline_utils.SourceType.SOMA, self.skeleton)
                self.mesh_renderer = SkeletalMeshRenderer(mesh)
            self.human = SkeletonInstance(self.skeleton, HUMAN_COLOR, self.source_offset)
        else:
            print(f'[view_motion] No source BVH at {bvh}; showing the robot only.', flush=True)

        self.duration = float(self.motion['timestamps'][-1])
        if self.animation is not None:
            self.duration = max(self.duration, self.animation.num_frames / self.animation.sample_rate)
        self.playback_time = 0.0

    def stats(self):
        return self.metadata.get('retarget', {}).get('stats', {})

    # ------------------------------------------------------------------ frame

    def update(self, dt):
        if self.playing:
            self.playback_time += dt * self.speed
            if self.loop and self.duration > 0:
                self.playback_time %= self.duration
        self.playback_time = min(max(self.playback_time, 0.0), self.duration)

        root_pos, root_quat_wxyz, joint_pos = retarget.sample(self.motion, self.playback_time)
        if self.side_by_side:
            root_pos = root_pos + np.array([0.0, 1.0, 0.0])
        self.joint_q[0:3] = root_pos
        self.joint_q[3:7] = root_quat_wxyz[[1, 2, 3, 0]]  # Newton stores xyzw
        for start, column in zip(self.robot_joint_q_start, self.joint_columns):
            self.joint_q[start] = joint_pos[column]
        self.model.joint_q.assign(self.joint_q)
        self.newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state, None)
        if self.animation is not None:
            self.human.set_local_transforms(self.animation.sample(self.playback_time))

    def render(self, wall_time):
        self.viewer.begin_frame(wall_time)
        if self.animation is not None and self.show_human:
            self.mesh_renderer.draw(self.viewer, self.human, self.human.color, 0)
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
        ui.set_next_window_size(ui.ImVec2(460, 0), ui.Cond_.first_use_ever)
        ui.begin('Motion')
        path = self.npz_paths[self.index]
        ui.text(f'{self.index + 1} / {len(self.npz_paths)}   {path.stem}')
        if ui.button('Prev'):
            self.load(self.index - 1)
        ui.same_line()
        if ui.button('Next'):
            self.load(self.index + 1)
        source = self.metadata.get('source', {})
        if source.get('content_natural_desc_1'):
            ui.text_wrapped(source['content_natural_desc_1'])
        stats = self.stats()
        if stats:
            ui.text(f"max joint speed {stats['max_joint_speed_rad_s']:.1f} rad/s  "
                    f"{stats['max_joint_speed_joint']}  frame {stats['max_joint_speed_frame']}")
            if ui.button('Jump to max speed'):
                self.playback_time = float(self.motion['timestamps'][stats['max_joint_speed_frame']])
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
        self.playing = False
        times = self.motion['timestamps']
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
        MotionViewer(viewer, args.robot, paths, args.dataset).run()


if __name__ == '__main__':
    main()
