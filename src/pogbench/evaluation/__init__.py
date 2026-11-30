"""Stage 4, testing and evaluation: the evaluation module.

``runner.run_experiment`` is the single entry point (``pogbench evaluate``). It builds the
reference and the prediction variants, measures them (``metrics``), compares them with the
reference (``analysis``) and writes the run folder (``report``): report.md, measurements.csv,
comparisons.csv, confusion.csv, plots/, predictions/, summary.json and manifest.json.

Keep this file free of imports so the subpackages never import each other in a loop.
"""
