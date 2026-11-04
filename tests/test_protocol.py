import numpy as np
import pytest

from pogbench.collect.protocol import (
    ScreenGeom,
    compile_protocol,
    list_protocols,
    parse_protocol,
    polyline_length_mm,
    schedule_sha256,
    segment_position,
)

SCREENS = [ScreenGeom(width_css=1512, height_css=982, px_per_mm=5.0),
           ScreenGeom(width_css=1920, height_css=1080, px_per_mm=3.78),
           ScreenGeom(width_css=1280, height_css=800, px_per_mm=4.4)]


@pytest.mark.parametrize("screen", SCREENS)
@pytest.mark.parametrize("name", sorted(list_protocols()))
def test_every_builtin_compiles_on_screen(name, screen):
    sched = compile_protocol(list_protocols()[name], screen, seed=3)
    for b in sched["blocks"]:
        for t in b["trials"]:
            for s in t["segments"]:
                pts = [(s["x"], s["y"])] if s["kind"] == "hold" else s.get("points", [])
                for x, y in pts:
                    assert 0 <= x <= 1 and 0 <= y <= 1, (name, b["name"])
                assert s["duration_ms"] > 0


def test_deterministic_given_seed():
    p = list_protocols()["adult_standard"]
    a = compile_protocol(p, SCREENS[0], seed=11)
    b = compile_protocol(p, SCREENS[0], seed=11)
    c = compile_protocol(p, SCREENS[0], seed=12)
    assert schedule_sha256(a) == schedule_sha256(b) != schedule_sha256(c)


def test_pursuit_runs_at_requested_speed():
    sched = compile_protocol(list_protocols()["adult_standard"], SCREENS[0], seed=0)
    block = next(b for b in sched["blocks"] if b["name"] == "pursuit_perimeter")
    for trial in block["trials"]:
        seg = trial["segments"][1]
        length = polyline_length_mm(np.array(seg["points"]), SCREENS[0])
        assert length / (seg["duration_ms"] / 1000) == pytest.approx(seg["speed_mm_s"], rel=0.01)


def test_segment_position_constant_speed():
    seg = {"kind": "path", "points": [[0.1, 0.5], [0.9, 0.5]], "duration_ms": 1000}
    assert segment_position(seg, 500, aspect=1.5) == pytest.approx((0.5, 0.5))
    assert segment_position(seg, 2000, aspect=1.5) == pytest.approx((0.9, 0.5))


def test_probes_only_for_adults_and_inside_dwell():
    adult = compile_protocol(list_protocols()["adult_standard"], SCREENS[0], seed=0)
    child = compile_protocol(list_protocols()["child_friendly"], SCREENS[0], seed=0)
    probes = [t["probe"] for b in adult["blocks"] for t in b["trials"] if "probe" in t]
    assert probes and all(p["letter"] in ("L", "R") for p in probes)
    assert all(500 <= p["at_ms"] <= 1800 for p in probes)
    assert not any("probe" in t for b in child["blocks"] for t in b["trials"])


def test_aoi_cue_is_counterbalanced():
    sched = compile_protocol(list_protocols()["adult_standard"], SCREENS[0], seed=0)
    block = next(b for b in sched["blocks"] if b["type"] == "aoi")
    two = [t for t in block["trials"] if len(t["aois"]) == 2]
    positions = {next(a["x_norm"] for a in t["aois"] if a["id"] == t["cue"]["aoi"]) for t in two}
    assert positions == {0.25, 0.75}


def test_invalid_protocol_gives_readable_error():
    with pytest.raises(ValueError, match="Invalid protocol"):
        parse_protocol("name: x\nblocks:\n  - {type: fixation, name: a, layout: {grid: [3]}}")
    with pytest.raises(ValueError, match="unique"):
        parse_protocol("name: x\nblocks:\n  - {type: break, name: a}\n  - {type: break, name: a}")
