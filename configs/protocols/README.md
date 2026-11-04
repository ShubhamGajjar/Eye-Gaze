# Custom recording protocols

Built-in protocols ship with the package in `src/pogbench/collect/protocols/`
(`adult_standard`, `child_friendly`, `quick_check`). A YAML file here with the same name
overrides a built-in; a new name adds a protocol to the recorder's menu.

Start by copying a built-in, then check it compiles:

```bash
uv run pogbench protocols my_protocol --width 1512 --height 982 --px-per-mm 5
```

Block types: `sync_flash`, `fixation` (grid / random / points), `pursuit` (perimeter,
lissajous, raster, spiral), `saccade`, `head_motion`, `look_away`, `aoi`, `break`. All
fields are documented in `src/pogbench/collect/protocol.py`. Bump `version` whenever you
change a protocol that has already been used for recordings.
