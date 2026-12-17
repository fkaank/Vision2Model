# Development asset notes

- `examples/` retains the existing MVP bracket image, four synthetic development fixtures and matching reference masks where available. The real bracket mask is the saved v0.7.4 whole-body mask, not ground truth. B05 has no mask because the previous mask dimensions did not match.
- `docs/media/` contains review renders extracted from the two successful local reconstruction results supplied by the project author. No additional source photographs, raw user output archives, model files, or private machine paths are bundled in the documentation.
- Original image authorship and redistribution rights were not documented in the supplied source archives. Before making the repository public, confirm the rights to the retained example images, derived masks and review renders, or replace/remove assets that cannot be cleared. The application MIT license does not grant rights to third-party assets or model outputs.
- The application supports user uploads independently of the bundled fixtures. If removing an example, update its entry in `webui.py` and the corresponding fixture tests.
