# motion-generator

## Project
Data preparation for the G1 23DoF SuperMimic project:
BONES-SEED BVH → NVIDIA SOMA Retargeter (v0.2.1) → Unitree G1 23DoF motion npz.
The downstream training repo is 23dof-supermimic. This is a production project that will be deployed on a real robot.

## Language
- Everything committed to this repo is in English: code, comments, docs, commit messages.
- Conversation may be in Chinese or English. Reply in the language I use.

## Working with me
- I am new to robotics and machine learning. When a new concept comes up, explain it briefly in the conversation first.
- Explanations stay in the conversation. Do not add learning notes, plans, or reports to this repo, and do not create new docs unless I ask.

## Repo rules
- Minimal and production-grade: keep only code, tests, configs, README.md, and CLAUDE.md.
- One robot model: robots/g1_23dof/model/g1_23dof.xml.
- Robot-specific values live in config files; code must not hard-code G1.
- The training data format is defined once, in this repo. Every npz carries an integer format_version; bump it on any format change.
- Never delete data files (BVH, npz, CSV).
- Small steps: one kind of change at a time; verify outputs are unchanged, then make a separate git commit.

## Current stage
Clean restart (2026-12-02): the old pipeline, configs and all generated data were removed; only the BONES-SEED download remains. SOMA configs for G1 23DoF are done (robots/g1_23dof/configs/, made with Robot Configurator, IK weights from the official G1 29DoF). Next: add retargeting that writes motion_format npz files.

## Environment
Ubuntu 24.04, RTX 5090 (32 GB), conda env `motion-generator`.