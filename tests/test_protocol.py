import pytest

from pogbench.collect.protocol import (
    ScreenGeom,
    compile_protocol,
    list_protocols,
    parse_protocol,
    reading_ms,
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
                if s["kind"] == "hold":
                    assert 0 <= s["x"] <= 1 and 0 <= s["y"] <= 1, (name, b["name"])
                assert s["duration_ms"] > 0


def test_deterministic_given_seed():
    p = list_protocols()["adult_standard"]
    a = compile_protocol(p, SCREENS[0], seed=11)
    b = compile_protocol(p, SCREENS[0], seed=11)
    c = compile_protocol(p, SCREENS[0], seed=12)
    assert schedule_sha256(a) == schedule_sha256(b) != schedule_sha256(c)


@pytest.mark.parametrize("name", sorted(list_protocols()))
def test_targets_never_move_and_no_keyboard_task(name):
    sched = compile_protocol(list_protocols()[name], SCREENS[0], seed=0)
    kinds = {s["kind"] for b in sched["blocks"] for t in b["trials"] for s in t["segments"]}
    assert kinds <= {"hold", "flash", "blank", "away", "aoi"}
    assert "probe_keys" not in sched
    assert not any("probe" in t for b in sched["blocks"] for t in b["trials"])


@pytest.mark.parametrize(("name", "seconds"), [("adult_standard", 60), ("child_friendly", 30), ("quick_check", 30)])
def test_builtin_lengths(name, seconds):
    sched = compile_protocol(list_protocols()[name], SCREENS[0], seed=0)
    assert abs(sched["estimated_duration_ms"] / 1000 - seconds) <= seconds * 0.15


@pytest.mark.parametrize("name", sorted(list_protocols()))
def test_runs_in_one_go(name):
    """No breaks; only the very first card waits for Space, later cards continue by themselves."""
    sched = compile_protocol(list_protocols()[name], SCREENS[0], seed=0)
    assert not any(b["type"] == "break" for b in sched["blocks"])
    cards = [b for b in sched["blocks"] if b.get("instructions")]
    cards += [t for b in sched["blocks"] for t in b["trials"] if t.get("instructions")]
    assert cards[0] is sched["blocks"][0] and cards[0]["card_ms"] is None
    assert all(c["card_ms"] is not None for c in cards[1:])


def test_adult_session_goes_from_easy_to_hard():
    sched = compile_protocol(list_protocols()["adult_standard"], SCREENS[0], seed=0)
    types = [b["type"] for b in sched["blocks"] if b["type"] != "sync_flash"]
    assert types == ["fixation", "fixation", "saccade", "fixation", "head_motion", "fixation"]
    assert sched["blocks"][1]["role"] == "calibration" and sched["blocks"][-2]["role"] == "validation"
    radius = {b["name"]: {s.get("radius_mm") for t in b["trials"] for s in t["segments"] if s["kind"] == "hold"}
              for b in sched["blocks"]}
    assert radius["calibration_9pt"] == {5.0}          # big dots first
    assert radius["small_edge_points"] == {2.5}        # small dots later
    assert radius["saccades"] == {None}                # only blocks that set a size get one


def test_cards_stay_up_long_enough_to_read():
    assert reading_ms("one two three four five six seven eight nine ten", 200) == 4200  # 1.2 s + 10 words
    words = " ".join(["word"] * 20)
    text = f"""
name: x
defaults: {{card_ms: 2000, read_wpm: 200}}
blocks:
  - {{type: fixation, name: a, layout: {{grid: [2, 2]}}, instructions: "start"}}
  - {{type: fixation, name: b, layout: {{grid: [2, 2]}}, instructions: "short"}}
  - {{type: fixation, name: c, layout: {{grid: [2, 2]}}, instructions: "{words}"}}
"""
    sched = compile_protocol(parse_protocol(text), SCREENS[0], seed=0)
    assert [b["card_ms"] for b in sched["blocks"]] == [None, 2000, 7200]  # long text gets more time


@pytest.mark.parametrize("name", sorted(list_protocols()))
def test_no_off_screen_arrow_task_in_builtins(name):
    """Removed on request: the left/right look-away arrows made people turn their neck."""
    sched = compile_protocol(list_protocols()[name], SCREENS[0], seed=0)
    assert not any(b["type"] == "look_away" for b in sched["blocks"])


@pytest.mark.parametrize("name", sorted(list_protocols()))
def test_no_picture_task_in_builtins(name):
    """Removed on request: the named-picture task (star, heart, ball, ...) is not in the built-ins.
    The ``aoi`` block type still works in custom protocols."""
    sched = compile_protocol(list_protocols()[name], SCREENS[0], seed=0)
    assert not any(b["type"] == "aoi" for b in sched["blocks"])


def test_no_head_check_right_before_head_motion():
    sched = compile_protocol(list_protocols()["adult_standard"], SCREENS[0], seed=0)
    head = next(b for b in sched["blocks"] if b["type"] == "head_motion")
    assert all(t["head_check"] is False for t in head["trials"] if t.get("instructions"))
    others = [b for b in sched["blocks"] if b.get("instructions") and b["type"] != "head_motion"]
    assert others and all(b["head_check"] for b in others)


def test_card_ms_rules():
    text = """
name: x
defaults: {card_ms: 1500}
blocks:
  - {type: fixation, name: a, layout: {grid: [2, 2]}, instructions: "first"}
  - {type: fixation, name: b, layout: {grid: [2, 2]}, instructions: "second"}
  - {type: fixation, name: c, layout: {grid: [2, 2]}, instructions: "third", card_ms: 3000}
"""
    sched = compile_protocol(parse_protocol(text), SCREENS[0], seed=0)
    assert [b["card_ms"] for b in sched["blocks"]] == [None, 1500, 3000]
    plain = compile_protocol(parse_protocol(text.replace("defaults: {card_ms: 1500}", "")), SCREENS[0], seed=0)
    assert [b["card_ms"] for b in plain["blocks"]] == [None, None, 3000]  # default: wait for Space


def test_segment_position():
    assert segment_position({"kind": "hold", "x": 0.2, "y": 0.7, "duration_ms": 900}) == (0.2, 0.7)
    assert segment_position({"kind": "flash", "duration_ms": 250}) is None


def test_removed_block_types_and_fields_are_rejected():
    with pytest.raises(ValueError, match="Invalid protocol"):
        parse_protocol("name: x\nblocks:\n  - {type: pursuit, name: a, path: perimeter}")
    with pytest.raises(ValueError, match="Invalid protocol"):
        parse_protocol("name: x\nblocks:\n  - {type: fixation, name: a, layout: {grid: [3, 3]}, probe: true}")


def test_aoi_cue_is_counterbalanced():
    proto = parse_protocol("name: x\nblocks:\n  - {type: aoi, name: a, n_trials: 8, n_objects: [2, 4]}")
    sched = compile_protocol(proto, SCREENS[0], seed=0)
    block = next(b for b in sched["blocks"] if b["type"] == "aoi")
    two = [t for t in block["trials"] if len(t["aois"]) == 2]
    positions = {next(a["x_norm"] for a in t["aois"] if a["id"] == t["cue"]["aoi"]) for t in two}
    assert positions == {0.25, 0.75}


def test_invalid_protocol_gives_readable_error():
    with pytest.raises(ValueError, match="Invalid protocol"):
        parse_protocol("name: x\nblocks:\n  - {type: fixation, name: a, layout: {grid: [3]}}")
    with pytest.raises(ValueError, match="unique"):
        parse_protocol("name: x\nblocks:\n  - {type: break, name: a}\n  - {type: break, name: a}")
