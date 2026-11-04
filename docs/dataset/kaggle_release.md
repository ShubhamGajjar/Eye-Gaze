# Releasing the dataset on Kaggle

Faces are personal (biometric) data. Treat a Kaggle upload as publishing: it can be copied
and cached even if deleted later.

## Before anything leaves the laptop

1. **Ethics approval.** Ask the course staff (Michael Wan) whether sharing recordings of
   people outside the team needs Northeastern IRB approval. Recording children almost
   certainly does. Don't release until the answer is yes.
2. **Consent level per participant**, recorded in each session's `meta.json`:
   `team_only` (never exported), `private_kaggle`, or `public`. The exporter enforces this,
   and **never** puts a minor in a public export.
3. **Start private.** A private Kaggle dataset shared with named classmates as collaborators
   covers "so all my friends can access it" without making faces public.

## Build the folder

```bash
uv run pogbench validate data/raw
uv run pogbench annotate data/raw          # adds face/eye crops and gaze labels
uv run pogbench export kaggle data/raw \
    --out data/exports/v1 --owner <kaggle-username> --slug webcam-gaze-cs5330
```

Options: `--include-frames` adds full camera frames (large), `--no-crops` skips crops,
`--visibility public --confirm-public` for a public release (adults with `public` consent only).

The folder contains `labels.csv`/`.parquet`, `participants.csv`, `sessions.csv`, per-session
timing logs, the crops, participant-disjoint splits, a datacard `README.md`, and
`dataset-metadata.json`. Session metadata is cleaned of operator notes, operator codes, exact
age, browser strings and camera names.

## Upload (a deliberate, manual step)

```bash
uv tool install kaggle                 # once; put your API token in ~/.kaggle/kaggle.json
kaggle datasets create -p data/exports/v1 --dir-mode zip      # creates a PRIVATE dataset
# later versions:
kaggle datasets version -p data/exports/v2 --dir-mode zip -m "add 5 participants"
```

Then on kaggle.com → your dataset → Settings → Collaborators, add your classmates.
Build each version in a new folder; the exporter refuses to write into a non-empty one.

## Licence

Default `CC-BY-NC-SA-4.0` (non-commercial, share-alike). The datacard also forbids
re-identification and face recognition. Change the licence only with the team's agreement.
