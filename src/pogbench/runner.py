"""Experiment runner (workstream C, M1): reads configs/experiments/*.yaml, caches one output
per (session, model, config hash) with a done-marker, writes runs/<id>/manifest.json via
pogbench.manifest.build_manifest."""
