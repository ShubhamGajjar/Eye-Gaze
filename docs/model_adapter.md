# Model adapter (workstream B → pipeline)

Draft interface: `src/pogbench/models/base.py` (`AdapterSpec`, `GazeModel`). Each model
declares its input (normalized face / eyes / full frame, size, channel order, normalization
parameters), output convention, and training data (so it is never scored on data it saw), and
implements `predict(batch)`. Register it in `src/pogbench/models/adapters/<name>.py` with
`@MODELS.register("<name>")`. To be finalised by workstream B.

Our dataset's crops already match MPIIFaceGaze / ETH-XGaze normalization (focal 960 px,
600 mm, 224×224 faces, 60×36 eyes, RGB), and `labels.parquet` carries `gaze_norm_pitch_deg`
and `gaze_norm_yaw_deg` in the same convention.
