# Running on macOS, Windows, Linux and GPUs

All OS-specific code lives in `src/pogbench/hardware.py`; everything else uses `pathlib` and
plain Python. The recorder UI runs in Chrome, so camera access, full screen and HiDPI behave
the same on every OS.

| | macOS (Apple silicon) | Windows 10/11 | Linux / NEU cluster |
|---|---|---|---|
| Install | `uv sync` | `uv sync` | `uv sync` |
| Recorder | Chrome | Chrome or Edge | Chrome/Chromium (desktop only) |
| MediaPipe (annotate) | CPU | CPU | CPU |
| torch device (`--extra train`) | `mps` | `cpu` by default (see below) | `cuda` |
| Notes | Allow the camera for Chrome in Privacy & Security; Center Stage off | Windows Studio Effects (Eye contact!) off | headless nodes: annotate/train only, no recording |

## Choosing the compute device

```python
from pogbench.hardware import select_device
device = select_device()          # cuda > mps > cpu; override with POGBENCH_DEVICE=cpu|mps|cuda:1
```

Asking for a device that is not there raises instead of silently using the CPU, so a cluster
job never trains on CPU by accident. `uv run pogbench doctor` shows what each machine has.

## Training extras

```bash
uv sync --extra train
```

PyPI's torch wheels include MPS on Apple silicon and CUDA on Linux. On **Windows with an
NVIDIA GPU**, install a CUDA wheel from the PyTorch index instead — follow the "uv" section of
the PyTorch install page and add the index under `[tool.uv.sources]` with a
`sys_platform == 'win32'` marker. Workstream C owns this when training starts.

## Disk and memory

- A 7-minute 1080p session is about 2–3 GB of JPEGs; `annotate` adds roughly 5–10 % for crops.
- `annotate` streams frames one at a time, so RAM stays small on any laptop.
- Keep `data/` on a local SSD; point `POGBENCH_DATA_DIR` (or `configs/paths.local.yaml`)
  elsewhere if the repo lives on a small or synced drive.
