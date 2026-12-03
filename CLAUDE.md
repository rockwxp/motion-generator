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
Clean restart (2026-12-02): the old pipeline, configs and all generated data were removed; only the BONES-SEED download remains. SOMA configs for G1 23DoF are done (robots/g1_23dof/configs/, made with Robot Configurator, IK weights from the official G1 29DoF).
Retargeting done (2026-12-03): all 142,220 BONES-SEED motions → motions/retarget/g1_23dof/ (npz at 50 fps + index.jsonl, local only), 0 rejected, 0 failed. Penetration is not handled and fast joints are only recorded (max joint speed p99 32 rad/s, max 203 rad/s on hip yaw); filtering belongs to the training stage. tools/view_motion.py plays npz next to the source BVH (--grid up to 25 stays smooth).
Next: review high-joint-speed motions in the viewer, then hand the data to 23dof-supermimic.

## Environment
Ubuntu 24.04, RTX 5090 (32 GB), conda env `motion-generator`.