# Changelog

## v0.8.1-mvp — Vision2Model

- Rebranded the local mesh-first MVP from Vision2STEP to Vision2Model.
- Retained the local FastAPI studio, shape inference, interactive mesh viewer, diagnostics and GLB/OBJ/STL exports.
- Added documented benchmark evidence from two successful Windows GPU runs.
- Pinned new upstream installations to the source commit used in those runs and expanded the model revision to its full hash.
- Added a doctor check to the renamed Windows launcher, preventing startup with incomplete model installations.
- Updated setup instructions, dependency/asset notices and Git exclusions for local data.
- No changes to model inference settings or mesh construction algorithms. Text prompts remain metadata only.

## v0.8.1 — Mesh-first studio (pre-rename)

Adapted the original web interface for Hunyuan3D shape generation, local job management and mesh exports.

## Earlier Vision2STEP experiments (archived separately)

Explored semantic planning, segmentation, depth estimation, geometry inference and CAD compilation; replaced direct LLM CAD planning with specialized mesh reconstruction after repeated spatial planning failures.
