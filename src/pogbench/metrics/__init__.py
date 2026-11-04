"""Metric registry. Definitions come from workstream B's metric spec (docs/metric_spec.md);
one registered function runs identically on ground truth and on predictions."""

from pogbench.registry import Registry

METRICS = Registry("metric")
