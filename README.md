# Motion Generator

Data preparation for the Unitree G1 23DoF SuperMimic project:

```text
BONES-SEED BVH  →  NVIDIA SOMA Retargeter  →  G1 23DoF motion npz  →  23dof-supermimic (training)
```

Current state: dataset download only. The SOMA robot configuration will be rebuilt with
Robot Configurator, followed by retargeting of the full dataset.

## Layout

```text
robots/g1_23dof/model/      Official Unitree G1 23DoF MJCF, URDF and meshes (unchanged)
tools/download_dataset.py   Download, verify and extract BONES-SEED
tests/                      Offline unit tests
motions/                    Local data, not tracked by Git
```

## Setup

Ubuntu with an NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate motion-generator
```

## Download BONES-SEED

The dataset is gated: accept the license on
[Hugging Face](https://huggingface.co/datasets/bones-studio/seed), then log in.

```bash
hf auth login
python tools/download_dataset.py
```

The archive is about 45 GB; with the extracted BVHs it needs about 320 GB of disk. It is pinned to one dataset revision, checked
with SHA-256, and safe to re-run: partial downloads resume and existing files are verified,
never overwritten.

Output in `motions/source/bones_seed/`:

| File | Content |
| --- | --- |
| `<name>.bvh` | One motion per file (142,220 files) |
| `<name>.source.json` | Provenance: dataset revision, archive member, SHA-256, license |
| `dataset_index.jsonl` | One line per BVH: path, SHA-256, archive member |
| `metadata/seed_metadata_v004.csv` | Official per-motion descriptions |
| `LICENSE.md` | BONES-SEED license |
| `soma_uniform.tar.gz` | Original archive |

## Tests

```bash
python -m unittest discover -s tests
```

## Licenses

Motion data by [Bones Studio](https://bones.studio/), subject to the
[BONES-SEED license](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md).
The robot model is from Unitree; see `robots/g1_23dof/model/LICENSE.unitree`.
Motion data stays outside Git.
