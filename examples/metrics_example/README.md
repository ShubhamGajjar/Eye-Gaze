# Worked example: from a gaze trace to measurements and error scores

Four 2-object AOI trials in the recorder's own formats (`SYN01_example/`: `meta.json`,
`events.csv` with `aoi_layout` / `cue_on` / `cue_spoken`, `aois.json`) with two synthetic traces
instead of video: an exact reference and an imperfect prediction, both sampled every 100 ms.

```bash
uv run eyegaze metrics-example      # runs it and checks every number against expected.json
uv run python examples/metrics_example/make_example.py   # regenerates SYN01_example/ (deterministic)
```

## Trial 1, step by step (target `star`, cue at 1500 ms, window [1500, 3500))

1. **Samples → states.** The `ball` AOI is x 180–780, the `star` AOI x 1140–1740 (both y 270–810).
   Reference samples at (480, 540) are `ball`, at (1440, 540) `star`. Prediction samples at
   2900 and 3000 have `status = no_face` → unknown (`track_fail`).
2. **States → time.** Each sample covers the 100 ms until the next one. In the window the
   reference is `ball` 1500–2100 (600 ms) and `star` 2100–3500 (1400 ms). The prediction is
   `ball` 1500–2300 (800), `star` 2300–2900 (600), unknown 2900–3100 (200), `star` 3100–3500 (400).
3. **Coverage.** Reference 2000/2000 = 1.00; prediction 1800/2000 = 0.90 ≥ 0.5, so eligible.
4. **Dwell and proportion.** Target dwell 1400 vs 1000 ms; distractor 600 vs 800 ms;
   proportion 1400/2000 = 0.700 vs 1000/1800 = 0.556.
5. **Latency.** Both start on the distractor at the cue. Reference: first ≥ 200 ms star run starts
   at 2100 → 600 ms. Prediction: the run starts at 2300 and the later gap does not matter → 800 ms.
6. **Errors (prediction − reference).** Latency +200 ms (the delay built into the prediction);
   target dwell −400 ms (−200 from the delay, −200 from the lost face); proportion −0.144.

Trials 2–4 cover a trial with no target look (both say `no_response` → agree), a trial whose
prediction loses too much data (coverage 0.35 → excluded, with the reason) and a trial where a
100 ms gap inside a short look makes the latency `uncertain`. All answers: `expected.json` and
docs/metric_spec.md.

These checks validate the measurement calculator. They do not validate webcam preprocessing or
a real model.
