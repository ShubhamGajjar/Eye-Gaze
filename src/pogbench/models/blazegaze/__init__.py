"""BlazeGaze (WebEyeTrack, Davalos et al. 2025, MIT licence): a small pretrained gaze CNN.

* ``weights.py`` — read the published TF.js weights (no torch needed).
* ``geometry.py`` — the authors' preprocessing (eye strip, head vector, 3-D face origin),
  copied from their code so the pretrained weights see what they were trained on.
* ``net.py`` — the encoder in PyTorch (``uv sync --extra train``).
* ``features.py`` — ``pogbench blazegaze``: per-session features → ``data/derived/<id>/blazegaze.npz``.
* ``head.py`` — the small gaze head and the per-person calibration in NumPy, used by the
  ``blazegaze`` model adapter (``models/adapters/blazegaze.py``), so scoring needs no torch.

Paper: arXiv 2508.19544. Code and weights: github.com/RedForestAI/WebEyeTrack (pinned commit in
``pogbench.collect.assets``).
"""
