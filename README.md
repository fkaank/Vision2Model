# Vision2Model

**Local AI-powered image-to-3D reconstruction.**

Vision2Model is a Windows-first Python application that turns a single image into a downloadable 3D mesh using Hunyuan3D 2.1 on a local NVIDIA GPU. It combines a FastAPI web studio, a local inference worker, mesh validation, interactive previews and reproducible export diagnostics. No cloud inference, API key or external viewer is required.

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue) ![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-EE4C2C) ![CUDA 12.4](https://img.shields.io/badge/CUDA-12.4-76B900) ![MVP v0.8.1](https://img.shields.io/badge/MVP-v0.8.1-blue)

## Demonstration

These are actual, untextured mesh review renders from the December 17, 2026 GPU experiments, not conceptual illustrations.

| Mechanical object — L-bracket | Organic object — mushroom |
| :---: | :---: |
| ![L-bracket reconstructed mesh](docs/media/bracket-review.jpg) | ![Mushroom reconstructed mesh](docs/media/mushroom-review.jpg) |
| 74.45 s · 376,420 faces | 60.69 s · 327,340 faces |

The bracket preserves the two plates and openings; the mushroom captures the recognizable shape but includes unwanted background geometry. Both meshes are watertight with a single connected body. See [benchmark details](docs/BENCHMARKS.md) for measurement definitions and settings.

## Features

- Single-image, fully local shape generation using Hunyuan3D 2.1 (FP16).
- Dark-themed FastAPI studio with image upload, built-in examples, optional masks, generation presets and seed controls.
- Sequential GPU jobs, stage progress, live logs, cancellation and a ten-minute worker timeout.
- Offline WebGL2 interactive GLB preview and CPU multi-view renders.
- GLB, OBJ and STL export with reimport checks, geometry metrics and downloadable diagnostic ZIPs.
- CLI for reproducible experiments and a runtime readiness check.

**Scope:** This MVP is image-conditioned, not text-conditioned. The optional instruction is stored in the run metadata but does not select or modify geometry. For target isolation, supply an isolated image, an alpha channel or a matching mask. The application produces meshes, not dimensionally calibrated CAD or STEP solids.

## Architecture

```mermaid
flowchart LR
    A[Image / optional mask] --> B[RGBA preparation]
    B --> C[Hunyuan3D 2.1 shape inference]
    C --> D[Mesh validation]
    D --> E[GLB / OBJ / STL]
    D --> F[Preview + diagnostics]
    G[FastAPI local studio] --> B
    E --> G
    F --> G
```

FastAPI supervises a separate Python worker for each job. The worker prepares the input, loads the locally installed model, runs shape-only inference, validates and exports the mesh, and produces review views. Jobs run one at a time to limit GPU contention. Model weights, vendor source, user inputs and generated outputs are excluded from version control.

## Quick start

### Requirements

- Windows 10/11, Python 3.11 with the `py` launcher, Git for Windows.
- NVIDIA GPU with a CUDA-compatible driver. Tested on an RTX 4070 Ti SUPER (16 GB); the application defaults to an 11.5 GiB PyTorch allocator cap. Other GPUs and operating systems are not validated.
- At least 20 GB free disk space and preferably 32 GB system RAM with an enabled system-managed page file.
- Internet access for initial installation only. Review the [upstream model license](https://huggingface.co/tencent/Hunyuan3D-2.1/blob/07d6dc9694e0ea942683bf6e3e374887d9f5b054/LICENSE) before downloading or using the model.

### Installation

Download or clone this repository, open Command Prompt in its root, then run:

```cmd
setup.cmd
```

Setup creates `.venv`, installs CUDA 12.4 PyTorch wheels and the pinned shape/web dependencies, fetches the recorded Hunyuan3D source revision for new installations and downloads the approximately 7.37 GB shape checkpoint. It does not download the texture-generation models. A final doctor check verifies imports, checkpoint paths and CUDA availability.

### Launch the studio

```cmd
start_vision2model_web.cmd
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) if the browser does not open automatically. Choose a single-object photo or an example, select **Balanced**, then click **Generate 3D model**. Inspect the mesh and download GLB, OBJ, STL or the complete diagnostic bundle. The application binds to localhost; it is not intended as a public or multi-user server.

If upgrading the previous v0.8.1 workspace, retain `.venv`, `vendor/`, `models/` and any outputs you want. Replace the source files and use the renamed launcher; no weight download is needed if the existing files pass the doctor check. The old launcher is no longer part of the release.

### Command line

```cmd
.venv\Scripts\python.exe generate_3d.py --image examples\bracket.png --out outputs\bracket_raw
```

For comparison with the retained reference mask:

```cmd
.venv\Scripts\python.exe generate_3d.py --image examples\bracket.png --mask examples\bracket_mask.png --out outputs\bracket_masked
```

Use a new output directory for every run. The CLI has no enforced wall-clock timeout; the web worker has a 600-second limit. The successful benchmark runs used **raw** images, without the saved reference mask.

### Troubleshooting

```cmd
.venv\Scripts\python.exe generate_3d.py --doctor
.venv\Scripts\python.exe download_weights.py
```

If the vendor directory is missing, run `setup.cmd`. If only checkpoint/config files are missing, use `download_weights.py`, then rerun the doctor. The launcher now runs the doctor before opening the studio. A passing doctor is not a full inference test. For decoder out-of-memory errors, try the Low memory preset; reduce competing GPU workloads for loading/diffusion errors. The allocator cap is not a limit on total GPU usage.

## Benchmarks

Two successful local runs on Windows, RTX 4070 Ti SUPER, PyTorch 2.6.0+cu124. Seed 42, 30 steps, resolution 256, chunks 4,000, guidance 5.0.

| Metric | L-bracket | Mushroom |
| --- | ---: | ---: |
| Worker total | 74.45 s | 60.69 s |
| Shape inference | 31.26 s | 30.77 s |
| Peak PyTorch allocation | 7.63 GiB | 7.63 GiB |
| Peak PyTorch reservation | 8.02 GiB | 8.02 GiB |
| Faces | 376,420 | 327,340 |
| Connected bodies | 1 | 1 |
| Watertight | Yes | Yes |
| Degenerate faces | 0 | 0 |
| GLB / OBJ / STL reimport | Pass | Pass |

These are two observed runs from the pre-rename MVP, not a broad accuracy or speed benchmark. Visual quality was reviewed informally, not automatically graded. Times include model loading, mesh checks, exports and review renders, but exclude web queue wait. See the [sanitized benchmark records](docs/benchmark-results.json).

## Engineering journey

Originally called Vision2STEP, the project explored an image-to-CAD pipeline with Qwen3-VL, MolmoPoint, SAM3, Depth Anything 3 and CadQuery. Experiments revealed that reliable segmentation and depth evidence did not guarantee correct numerical CAD planning. In particular, malformed plans, incorrectly placed plates and duplicate cutting operations caused reconstruction failures.

The MVP pivoted to a specialized image-to-3D model and retained the local web application, GPU orchestration and validation workflow. This trades parametric CAD and dimensional accuracy for a more dependable mesh reconstruction baseline. The project demonstrates model selection, resource-aware inference, failure analysis, architecture iteration and end-to-end application development; it does not claim to have trained the Hunyuan3D model.

## Repository layout

```text
Vision2Model/
├── generate_3d.py           # local inference worker and CLI
├── mesh_utils.py            # preparation, validation, export, review renders
├── webui.py                 # local FastAPI studio and job supervisor
├── web_static/              # browser UI and WebGL2 viewer
├── download_weights.py      # pinned official shape weights
├── setup.cmd                # Windows installation
├── start_vision2model_web.cmd
├── requirements-shape.txt
├── requirements-web.txt
├── examples/               # existing development fixtures and reference masks
├── tests/                  # CPU/offline regression tests
└── docs/                   # benchmark evidence and usage notes
```

## Tests

With the environment installed:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests exercise mask preparation, mesh validation, format round trips, preview rendering, web routes, subprocess job supervision, cancellation/failure handling and timeouts. They use CPU-generated meshes and do not require a model checkpoint. Actual GPU inference was demonstrated in the two recorded pre-rename runs; the release packaging changes have not been rerun on Windows/CUDA.

## Known limitations

- Image-only shape conditioning; prompts are metadata, not active controls.
- Raw RGB input does not automatically remove backgrounds; transparent input or masks are recommended when required.
- Hidden surfaces are inferred. Visual similarity, wall thickness, precise holes and physical dimensions are not guaranteed.
- No textures, parametric feature history, STEP output, automatic AI grading or automatic mesh repair.
- Mesh watertightness does not imply printability or engineering accuracy. Preview rendering is approximate.
- Local jobs are tracked in memory; previous outputs remain on disk but are not rediscovered when the server restarts. Viewer supports the project's single-mesh GLB output rather than general glTF.

## Credits and licensing

Application source: MIT, copyright Kaan Karagoz. The underlying [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) model and upstream code are developed by Tencent and are separately licensed under Tencent's Hunyuan 3D 2.1 Community License Agreement. This repository does not redistribute the upstream source checkout or weights. Dependencies retain their respective licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).

The example images and review renders are development assets, not included in the MIT grant for the application code. Verify ownership or permission before publishing assets whose provenance is not documented; see [asset notes](docs/ASSETS.md).
