"""Stage 2, checks and audits: is a recording fit to use before anything learns from it or scores it?

``validate`` checks the data contract, ``quality`` checks image quality and the sync flash (run by
``pogbench annotate``), and ``audits`` holds the pipeline's own checks (annotation, timestamps,
contract version, possibly one person under two ids).
"""
