# GitHub release checklist

1. Confirm redistribution rights for the example images and review renders (see ASSETS.md). Review the upstream model license and notices.
2. Create a GitHub repository named `Vision2Model` (or `vision2model`). Suggested description: **Local AI-powered image-to-3D reconstruction studio using Hunyuan3D, PyTorch and FastAPI.**
3. In the extracted project root, run the commands below. If reusing an existing Git repo, update its remote instead of initializing another repository. Inspect staged files before committing; do not commit credentials, model weights, vendor checkouts, environments or private outputs.

```cmd
git init
git add .
git status
git commit -m "Release Vision2Model MVP"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Vision2Model.git
git push -u origin main
git tag v0.8.1-mvp
git push origin v0.8.1-mvp
```

4. On GitHub, create a release from `v0.8.1-mvp` titled **Vision2Model v0.8.1 — MVP**. Suggested notes are below. GitHub automatically provides the source archive; do not attach models or private outputs. The project is prepared locally, not published automatically.

## Suggested release notes

Vision2Model is a local image-to-3D reconstruction studio powered by Hunyuan3D 2.1. This MVP includes a browser-based workflow, CUDA shape inference, interactive GLB previews, validated GLB/OBJ/STL exports and diagnostic reports. Two recorded local benchmarks produced watertight meshes in 60.69–74.45 seconds with peak PyTorch allocation of 7.63 GiB on an RTX 4070 Ti SUPER. The release is image-conditioned only; text is saved as metadata. Outputs are meshes rather than parametric STEP solids. Setup downloads third-party model files separately under their applicable license.

Suggested topics: `image-to-3d`, `3d-reconstruction`, `hunyuan3d`, `local-ai`, `pytorch`, `cuda`, `fastapi`, `mesh-generation`, `computer-vision`.
