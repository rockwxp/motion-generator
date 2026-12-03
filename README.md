# Motion Generator

Data preparation for the Unitree G1 23DoF SuperMimic project:

```text
BONES-SEED BVH  →  NVIDIA SOMA Retargeter  →  G1 23DoF motion npz  →  23dof-supermimic (training)
```

Current state: dataset download, SOMA robot configuration for G1 23DoF, and batch retargeting to
motion npz files.

## Layout

```text
motion_generator/
  bones_seed.py             Pinned BONES-SEED download, extraction and verification
  motion_format.py          The motion npz format (single definition, format_version)
  retarget.py               Batched SOMA retargeting, resampling, validity checks, npz export
tools/download_bones_seed.py  Command-line entry for the dataset
tools/retarget_bones_seed.py  Command-line entry for retargeting
tools/view_motion.py        Viewer: retargeted npz on the robot next to its source BVH
tools/soma_tuning.py        Launcher for SOMA's Robot Configurator and interactive converter
robots/g1_23dof/model/      Official Unitree G1 23DoF MJCF, URDF and meshes (unchanged)
robots/g1_23dof/configs/    SOMA configs made with Robot Configurator
robots/g1_23dof/retarget.json  Source facing direction and output frame rate
tests/                      Offline unit tests
motions/                    Local data, not tracked by Git
```

## Setup

Ubuntu with an NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate motion-generator
```

## BONES-SEED dataset

The dataset is gated: accept the license on
[Hugging Face](https://huggingface.co/datasets/bones-studio/seed), then log in and download.

```bash
hf auth login
python tools/download_bones_seed.py
```

The archive is about 45 GB; with the extracted BVHs it needs about 320 GB of disk. It is pinned
to one dataset revision and checked with SHA-256. Re-running is safe: partial downloads resume,
existing files are verified and never overwritten.

Check an existing local copy without network access:

```bash
python tools/download_bones_seed.py --verify
```

Output in `motions/source/bones_seed/` (index paths are relative to this folder):

| Path | Content |
| --- | --- |
| `bvh/<name>.bvh` | One motion per file (142,220 files) |
| `dataset_index.jsonl` | One line per BVH: path, SHA-256, archive member |
| `provenance.json` | Shared provenance: dataset revision, archive and license SHA-256 |
| `metadata/seed_metadata_v004.csv` | Official per-motion descriptions |
| `archive/soma_uniform.tar.gz` | Original archive |
| `LICENSE.md` | BONES-SEED license |

## SOMA robot configuration

`robots/g1_23dof/manifest.json` registers the robot with SOMA. The configs under
`robots/g1_23dof/configs/` are made with SOMA's Robot Configurator and checked with its
interactive converter. Both apps run from a source checkout of
[NVIDIA/soma-retargeter](https://github.com/NVIDIA/soma-retargeter) at the installed commit
(default `../soma-retargeter`, or set `SOMA_REPO`). Run them from a desktop terminal:

```bash
python tools/soma_tuning.py configurator   # zero pose, link mapping, smooth filter; Save Configs
python tools/soma_tuning.py converter      # retarget the tuning motions and inspect them
```

The converter reads a small set of symlinked tuning BVHs from `motions/tuning/bvh/`.

## Retargeting

```bash
python tools/retarget_bones_seed.py --names walk_ff_loop_180_R_001__A046   # selected motions
python tools/retarget_bones_seed.py --limit 1000                            # first N of the index
python tools/retarget_bones_seed.py                                         # whole dataset
```

Motions of similar length are solved together on the GPU (`--batch-size`, default 128) while CPU
processes parse the next batch of BVH files (`--workers`, default 12). SOMA solves at the BVH rate
(120 fps); the result is resampled to `output_fps` in `retarget.json` as in BeyondMimic's
`csv_to_npz.py` (linear for positions and joint angles, slerp for the root quaternion). Joint names
come from the robot model.

Only invalid numbers are rejected: non-finite values or a non-unit root quaternion. Ground contact
and fast joints are not filtered here; the max joint speed (with its joint and frame) is recorded
so the training stage can filter by any threshold.

Output in `motions/retarget/<robot>/`:

| Path | Content |
| --- | --- |
| `npz/<name>.npz` | Accepted motions in the npz format below |
| `index.jsonl` | One line per motion and run: `ok`, `rejected` or `failed`, reason and stats |

Re-running continues where it stopped: valid npz files and motions rejected with the same inputs
are skipped, and existing files are never overwritten. An npz made from other inputs (changed BVH,
model or configs) is reported and left untouched.

`metadata_json` in each npz records the source BVH path and SHA-256, the SHA-256 of every robot
input file, the SOMA, Newton and Warp versions, the max joint speed, and selected fields of
`seed_metadata_v004.csv`.

### Viewing results

```bash
python tools/view_motion.py squat_001__A359 wave_R_001__A428   # by name
python tools/view_motion.py --fastest 50                        # highest max joint speed first
python tools/view_motion.py --names-file names.txt
python tools/view_motion.py --fastest 100 --grid 25           # 25 at once, Prev / Next by page
```

Plays the npz on the robot and the source BVH as a human mesh in SOMA's Newton viewer, with
Prev / Next, time slider, frame stepping, speed, and a jump to the max-joint-speed frame.
With `--grid N`, N motions play together on one clock, each starting at the centre of its grid
cell (`--spacing`, default 3 m). On an RTX 5090 the window stays at about 60 fps up to 25 motions
with human meshes (36: about 48 fps).

## Motion npz format

Defined in `motion_generator/motion_format.py`; every file carries `format_version` (currently 1).
Units are meters, radians and seconds; world frame is right-handed, X forward, Z up.

| Field | Shape | Meaning |
| --- | --- | --- |
| `format_version` | () | Integer format version |
| `timestamps` | (T,) | Seconds, strictly increasing |
| `root_pos` | (T, 3) | Pelvis position |
| `root_quat` | (T, 4) | Pelvis orientation, unit quaternion, w x y z |
| `joint_pos` | (T, J) | Joint angles in `joint_names` order |
| `joint_names` | (J,) | Actuated joint names |
| `metadata_json` | () | JSON object: source, robot, software versions |

## Tests

```bash
python -m unittest discover -s tests
```

## Licenses

Motion data by [Bones Studio](https://bones.studio/), subject to the
[BONES-SEED license](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).
The robot model is from Unitree; see `robots/g1_23dof/model/LICENSE.unitree`.
Motion data stays outside Git.
