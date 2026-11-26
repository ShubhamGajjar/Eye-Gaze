"""One file per model adapter, each registered with ``@MODELS.register("<name>")``.

* ``landmark_ridge`` — baseline (iris position + head pose → screen), not workstream B's model
* ``blazegaze`` — WebEyeTrack's pretrained BlazeGaze CNN, calibrated per person (features from
  ``pogbench blazegaze``)
* ``noisy_oracle``, ``geometry_check`` — diagnostics that read the reference on purpose

Importing this package registers them all.
"""

from pogbench.models.adapters import blazegaze, diagnostics, landmark_ridge  # noqa: F401
