"""MPIIFaceGaze loader — workstream C, milestone M2 (docs/PLAN.md).

To implement: lazy h5py reads of the normalized ``.mat`` files (one person ≈ 1.4 GB, never
load all 15 at once), **BGR → RGB swap** (the files were prepared for Caffe), one-time
conversion to 224×224 uint8, leave-one-person-out folds via :mod:`pogbench.data.splits`.
Test: red > blue on skin pixels after loading. Register with ``@DATASETS.register``.
"""
