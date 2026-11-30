"""Pipeline audits (stage 2): warnings about a recording that the contract validator does not
give, each saying what it limits, and the check for one person recorded under two ids."""

from __future__ import annotations

import pandas as pd

from pogbench.contracts import SCHEMA_VERSION
from pogbench.models.base import SessionInputs


def data_checks(inp: SessionInputs, validator_warnings: list[str], needs_derived: bool = True) -> list[str]:
    """Warnings the pipeline adds on top of the validator's, each with what it limits."""
    s, d = inp.session, inp.derived
    out = [f"validator: {w}" for w in validator_warnings]
    if d is None:
        if needs_derived:
            out.append("not annotated (run `pogbench annotate`): no labels, landmarks or model predictions")
    else:
        flashes = d.sync.get("flashes", [])
        missed = [f for f in flashes if f.get("latency_ms") is None]
        if flashes and missed:
            contrast = ", ".join(f"{f['contrast']:.1f}" for f in missed if f.get("contrast") is not None)
            out.append(f"sync flash not detected in {len(missed)}/{len(flashes)} flashes (contrast {contrast}); "
                       "display latency assumed 0 ms, so timing claims carry an unknown display delay")
        intr = (d.annotate.get("intrinsics") or {}).get("source")
        if intr == "fov_prior":
            out.append("camera intrinsics are a field-of-view guess (fov_prior): angular errors, normalized "
                       "crops and image models' screen points are approximate (the landmark baseline's "
                       "screen-px errors are not affected)")
    if s.meta.schema_version != SCHEMA_VERSION:
        out.append(f"recorded with contract {s.meta.schema_version} (current {SCHEMA_VERSION}): 1.0 sessions have "
                   "pursuit and L/R-probe trials that 1.1 replaced with static dots; re-record for results "
                   "comparable with new sessions")
    src = s.meta.capture.timestamp_source
    if src != "rvfc_captureTime":
        out.append(f"frame timestamps fell back to {src!r} (not camera capture times)")
    raw_order = pd.read_csv(s.root / "frames.csv", usecols=["frame_idx"])["frame_idx"] if (s.root / "frames.csv").is_file() else None
    if raw_order is not None and len(raw_order) > 1 and not raw_order.is_monotonic_increasing:
        out.append("frames.csv rows are not in frame order (loaders sort them; naive readers will not)")
    return out


def possible_duplicates(inputs: list[SessionInputs]) -> list[tuple[str, str, str]]:
    """(id, id, warning) for different participant ids that look like one person (same device
    and operator, close in time, same distance and iris size) — a participant split would leak
    them, so population models never train one on the other."""
    out = []
    for i, a in enumerate(inputs):
        for b in inputs[i + 1:]:
            ma, mb = a.session.meta, b.session.meta
            if ma.participant.participant_id == mb.participant.participant_id:
                continue
            if ma.device_id != mb.device_id or ma.consent.obtained_by != mb.consent.obtained_by:
                continue
            if abs((ma.created_at - mb.created_at).total_seconds()) > 2 * 3600:
                continue
            pa, pb = ma.precheck, mb.precheck
            if not (pa and pb and pa.distance_mm and pb.distance_mm and pa.iris_px and pb.iris_px):
                continue
            close = abs(pa.distance_mm - pb.distance_mm) / max(pa.distance_mm, pb.distance_mm) < 0.05 and \
                abs(pa.iris_px - pb.iris_px) / max(pa.iris_px, pb.iris_px) < 0.05
            if close:
                ia, ib = ma.participant.participant_id, mb.participant.participant_id
                out.append((ia, ib, f"{ia} and {ib} may be the same person (same device and operator, "
                            f"{abs((ma.created_at - mb.created_at).total_seconds()) / 60:.0f} min apart, distance "
                            f"{pa.distance_mm:.0f} vs {pb.distance_mm:.0f} mm, iris {pa.iris_px:.1f} vs "
                            f"{pb.iris_px:.1f} px); a participant split would leak them, so population models "
                            "never train one on the other"))
    return out
