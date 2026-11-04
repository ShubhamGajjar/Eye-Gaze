"""Training (workstream C, milestone M2). Tier 1: linear/MLP head on cached frozen features
(laptop, minutes). Tier 2: full fine-tuning per participant-disjoint fold (cluster, Slurm).

Device selection: ``pogbench.hardware.select_device()`` (CUDA > MPS > CPU, or
$POGBENCH_DEVICE). Augmentations: video-call degradations; horizontal flip with yaw negated.
"""
