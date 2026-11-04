"""Per-person calibration (stage 6, workstream C). Fit K = 0 / 5 / 9-point ridge affine or
quadratic maps on calibration windows only (``block_role == "calibration"`` in labels), then
de-normalize → camera ray → screen intersection (pogbench.geometry.screen.intersect_screen).
"""
