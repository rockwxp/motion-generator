# Motion Generator

Data preparation for the Unitree G1 23DoF SuperMimic project:

```text
BONES-SEED BVH  →  NVIDIA SOMA Retargeter  →  G1 23DoF motion npz  →  23dof-supermimic (training)
```

Current state: dataset download and the npz format definition. The SOMA robot configuration
will be built with Robot Configurator, followed by retargeting of the full dataset.

## Layout

```text
motion_generator/
  bones_seed.py             Pinned BONES-SEED download, extraction and verification
  motion_format.py          The motion npz format (single definition, format_version)
tools/download_bones_seed.py  Command-line entry for the dataset
robots/g1_23dof/model/      Official Unitree G1 23DoF MJCF, URDF and meshes (unchanged)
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
