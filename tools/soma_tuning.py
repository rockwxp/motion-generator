"""Launch the SOMA Robot Configurator or the interactive BVH converter on this repo's robots.

The SOMA apps are not part of the pip package, so they run from a source checkout of
NVIDIA/soma-retargeter at exactly the commit installed in this environment.

    python tools/soma_tuning.py configurator   # zero pose, mapping, smooth filter -> configs/
    python tools/soma_tuning.py converter      # retarget the tuning motions interactively

Configs are saved under robots/<robot>/configs/ and the manifest is updated by the app.
"""
import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_generator import REPO_ROOT  # noqa: E402
from motion_generator import bones_seed  # noqa: E402

ROBOTS = REPO_ROOT / 'robots'
WORK = REPO_ROOT / 'motions/tuning'

# Short, varied clips covering the checks in SOMA's configurator guide:
# standing, walking, start/stop, turning, deep knee bend, arm reach and lift, fast motion.
TUNING_MOTIONS = [
    'idle_loop_001__A021',
    'walk_ff_loop_180_R_001__A046',
    'walk_ff_start_180_R_001__A046',
    'turn_walk_270_001__A046',
    'squat_001__A359',
    'wave_R_001__A428',
    'reaching_far_R_001__A045',
    'raise_your_hand_R_001__A533',
    'pick_up_big_value_bill_R_001__A456',
    'warm_up_arms_001__A359',
    'jog_arc_cw_loop_001__A045',
]


def installed_soma_commit():
    direct_url = importlib.metadata.distribution('soma_retargeter').read_text('direct_url.json')
    return json.loads(direct_url)['vcs_info']['commit_id']


def checked_soma_repo(path):
    path = Path(path).resolve()
    head = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True, check=True).stdout.strip()
    expected = installed_soma_commit()
    if head != expected:
        raise SystemExit(f'SOMA checkout {path} is at {head}; installed package is {expected}. '
                         f'Run: git -C {path} checkout {expected}')
    return path


def link_tuning_motions(folder):
    """Symlink the tuning BVHs into one small folder; the dataset itself is not copied."""
    folder.mkdir(parents=True, exist_ok=True)
    for stem in TUNING_MOTIONS:
        source = bones_seed.DEFAULT_FOLDER / bones_seed.BVH_DIR / f'{stem}.bvh'
        if not source.is_file():
            raise SystemExit(f'Missing tuning BVH: {source}')
        link = folder / source.name
        if not link.is_symlink():
            link.symlink_to(source)
    return folder


def write_config(name, data):
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / name
    path.write_text(json.dumps(data, indent=2) + '\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('app', choices=['configurator', 'converter'])
    parser.add_argument('--soma-repo', type=Path, default=Path(os.environ.get(
        'SOMA_REPO', REPO_ROOT.parent / 'soma-retargeter')), help='NVIDIA/soma-retargeter checkout (env SOMA_REPO).')
    parser.add_argument('--robot', default='g1_23dof', help='Robot name in its manifest.json.')
    args = parser.parse_args()
    soma = checked_soma_repo(args.soma_repo)

    if args.app == 'configurator':
        script = soma / 'app/tools/robot_config_generator.py'
        defaults = soma / 'app/tools/assets/robot_configurator/robot_config_generator_config.json'
        config = json.loads(defaults.read_text())
        config['paths']['assets_root'] = str(ROBOTS)  # absolute path overrides SOMA's relative default
        config_path = write_config('robot_configurator_config.json', config)
    else:
        script = soma / 'app/bvh_to_csv_converter.py'
        config = json.loads((soma / 'assets/default_bvh_to_csv_converter_config.json').read_text())
        config.update({
            'import_folder': str(link_tuning_motions(WORK / 'bvh')),
            'export_folder': str(WORK / 'csv'),
            'retarget_target': args.robot,
            'extra_robot_paths': [str(ROBOTS)],
        })
        config_path = write_config('bvh_to_csv_converter_config.json', config)

    command = [sys.executable, str(script), '--viewer', 'gl', '--config', str(config_path)]
    print(' '.join(command), flush=True)
    raise SystemExit(subprocess.call(command, cwd=soma))


if __name__ == '__main__':
    main()
