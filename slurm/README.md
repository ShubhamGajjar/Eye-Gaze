# slurm/ — NEU cluster job templates (workstream C, milestone M2)

To come: `infer_array.sbatch` (one job per session) and `train_folds.sbatch` (one job per
leave-one-participant-out fold). Both run the same `uv run pogbench ...` commands as the
laptop, and `pogbench.hardware.select_device()` picks CUDA automatically. Check them with
`sbatch --test-only` before a full run.
