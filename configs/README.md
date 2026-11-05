# configs/

| Folder | What goes here | Owner |
|---|---|---|
| `paths.example.yaml` | Copy to `paths.local.yaml` (gitignored) to move the data folder | everyone |
| `protocols/` | Extra or overriding recording protocols (built-ins live in `src/pogbench/collect/protocols/`) | A — dataset |
| `datasets/` | One YAML per dataset adapter (MPIIFaceGaze, EVE, ours) | C — pipeline |
| `models/` | One YAML per model adapter + weights | B — models |
| `metrics/` | The metric spec: one entry per metric, with hand-computed test cases | B — metrics |
| `filters/` | Trace filter settings | C |
| `experiments/` | Experiments for `pogbench evaluate` (see `docs/user_guide.md`) | C |
| `train/` | Fine-tuning settings per protocol | C |
