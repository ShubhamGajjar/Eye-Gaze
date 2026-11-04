"""Dataset loaders. Every source (our sessions, MPIIFaceGaze, EVE, GazeCapture) is read into
the same session/label format so later stages never special-case a dataset."""

from pogbench.registry import Registry

DATASETS = Registry("dataset")
