"""Trace filters (stage 8, workstream C): gap fill ≤100 ms, median, Savitzky–Golay, Kalman/RTS,
AOI snapping, lag correction. Zero-phase versions by default (causal filters bias latency)."""

from pogbench.registry import Registry

FILTERS = Registry("filter")
