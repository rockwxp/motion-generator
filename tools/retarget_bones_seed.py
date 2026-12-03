"""Retarget BONES-SEED BVH motions to a robot and write motion_format npz files.

    python tools/retarget_bones_seed.py --limit 1000
    python tools/retarget_bones_seed.py --names walk_ff_loop_180_R_001__A046 squat_001__A359
    python tools/retarget_bones_seed.py --names-file motions/tuning/names.txt
    python tools/retarget_bones_seed.py                      # the whole dataset

Safe to re-run: finished motions are skipped and existing files are never overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_generator import REPO_ROOT, bones_seed, retarget  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--robot', default='g1_23dof', help='Folder name under robots/.')
    parser.add_argument('--dataset', type=Path, default=bones_seed.DEFAULT_FOLDER, help='BONES-SEED folder.')
    parser.add_argument('--out', type=Path, help='Output folder (default motions/retarget/<robot>).')
    parser.add_argument('--names', nargs='+', help='Motion names (BVH file stems).')
    parser.add_argument('--names-file', type=Path, help='Text file with one motion name per line.')
    parser.add_argument('--limit', type=int, help='Only the first N selected motions of the dataset index.')
    parser.add_argument('--batch-size', type=int, default=128, help='Motions solved together on the GPU.')
    parser.add_argument('--workers', type=int, default=12, help='CPU processes that parse BVH files.')
    args = parser.parse_args()

    names = list(args.names or [])
    if args.names_file:
        names += [line.strip() for line in args.names_file.read_text().splitlines() if line.strip()]
    entries = retarget.select_entries(args.dataset, names or None, args.limit)
    out = args.out or REPO_ROOT / 'motions/retarget' / args.robot
    summary = retarget.run(entries, out, args.robot, args.dataset, args.batch_size, args.workers,
                           log=lambda message: print(message, flush=True))
    print(json.dumps(summary))
    return 1 if summary['failed'] or summary['blocked'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
