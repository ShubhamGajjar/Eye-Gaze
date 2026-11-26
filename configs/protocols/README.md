# Custom recording protocols

Built-in protocols ship with the package in `src/pogbench/collect/protocols/`
(`adult_standard`, `child_friendly`, `quick_check`). A YAML file here with the same name
overrides a built-in; a new name adds a protocol to the recorder's menu.

Start by copying a built-in, then check it compiles:

```bash
uv run pogbench protocols my_protocol --width 1512 --height 982 --px-per-mm 5
```

Block types: `sync_flash`, `fixation` (grid / random / points), `saccade`, `head_motion`,
`look_away`, `aoi`, `break`. Targets are always static dots (no moving target, no keyboard
task for participants). The built-ins use neither `look_away` (off-screen arrows) nor `aoi`
(named pictures) — both were removed on request; add them in a custom protocol if needed.

Useful fields for short, one-go sessions: `defaults.card_ms` (cards after the first continue
by themselves after at least that many ms, longer if the text needs it at `defaults.read_wpm`
words per minute; the first card always waits for Space), per-block
`card_ms` and `target_radius_mm` (e.g. small dots for a precision level), and `hold_ms` on
`look_away`. All fields are documented in `src/pogbench/collect/protocol.py`. Bump
`version` whenever you change a protocol that has already been used for recordings.
