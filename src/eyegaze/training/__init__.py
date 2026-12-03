"""Stage 3, training: everything fitted to data, always on people other than the ones it is tested on.

``train`` fits the population baseline on training participants and saves an artifact that
records who it saw. ``calibration`` fits a per-person correction on that person's calibration
dots only (never scored).
"""
