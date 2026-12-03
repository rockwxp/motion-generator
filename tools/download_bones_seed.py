"""Download and extract BONES-SEED, or verify an existing local copy offline."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_generator import bones_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=bones_seed.DEFAULT_FOLDER)
    parser.add_argument('--verify', action='store_true',
                        help='Only re-hash every indexed BVH; no network access.')
    args = parser.parse_args()
    if args.verify:
        print(f'OK: {bones_seed.verify(args.folder)} BVHs match the index.')
    else:
        bones_seed.download(args.folder)


if __name__ == '__main__':
    main()
