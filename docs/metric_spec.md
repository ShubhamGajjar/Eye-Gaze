# Metric spec (workstream B)

One YAML entry per metric in `configs/metrics/`: definition, unit, input stream, anchor
event, window, denominator, parameters, validity and exclusion rules, aggregation level —
plus **hand-computed test cases** (tiny AOI sequences with expected values) that the code
must pass. See docs/PLAN.md §1.2 and §2 for the decisions that must be pinned down.

Anchor events available in our recordings (`events.csv`): `segment_start` (target onsets,
saccade jumps), `cue_on` / `cue_spoken` (spoken AOI cues), `sync_flash_on`. Targets are
static dots only (no smooth pursuit), so lag / time-shift measures use dot onsets.
