"""Result-table contract (owner: workstream C, metric definitions from B).

Metrics are written as one long table so any metric can be added without a schema change:
``participant, session, trial, model, config_hash, source, metric, value, unit, valid``.
To be implemented in milestone M1 of docs/PLAN.md.
"""

RESULT_COLUMNS = [
    "participant",
    "session",
    "trial",
    "model",
    "config_hash",
    "source",
    "metric",
    "value",
    "unit",
    "valid",
]
