# MVP benchmark evidence

The two local web jobs completed on December 17, 2026 with version `0.8.1-mesh-studio`, before the application was renamed. This release preserves the inference algorithm and defaults. [Sanitized metrics](benchmark-results.json) retain the recorded numerical results while omitting absolute local paths, job identifiers, prompts and raw logs.

Both runs used an RTX 4070 Ti SUPER (reported total 15.99 GiB), Torch 2.6.0+cu124, CUDA 12.4, FP16 shape checkpoint, seed 42, 30 diffusion steps, guidance 5, octree resolution 256, decoder chunks 4,000 and an 11.5 GiB allocator cap. Both used raw images, no supplied mask, and no text conditioning. The recorded upstream source commit is `82920d643c0dc2f7bfd7255f45f62d386edfe60c`.

| Stage (seconds) | L-bracket | Mushroom |
| --- | ---: | ---: |
| Image preparation | 0.017 | 0.012 |
| Runtime preflight | 3.056 | 4.870 |
| Model loading | 33.869 | 19.373 |
| Shape generation | 31.257 | 30.766 |
| Mesh validation | 0.292 | 0.237 |
| Export and reimport | 2.409 | 2.107 |
| Preview | 3.464 | 3.262 |
| Worker total (including overhead) | 74.448 | 60.689 |

Both outputs passed export/reimport and were marked `exported_ungraded`. Both had consistent winding, positive volume, one connected body, no degenerate faces and watertight geometry. The review sheets are actual CPU-generated views of the exported geometry. They are not ground-truth accuracy assessments. The mushroom includes an unwanted background plane; the bracket is visually plausible but not dimensionally measured.

Peak allocation (7.6269 GiB) and reservation (8.0176 GiB) are PyTorch allocator statistics, not whole-device VRAM usage. These two runs do not establish a minimum hardware requirement, generalization performance or guaranteed runtime. No texture generation was performed. Mesh output cannot be compared directly with earlier STEP/CAD success criteria.
