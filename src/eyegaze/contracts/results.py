"""Result-table contract (owner: workstream C, metric definitions from B).

``runs/<id>/measurements.csv`` is one long table, so any metric can be added without a schema
change. ``family`` is ``spatial`` (one row per scope: ``evaluation``, ``block:<name>``,
``calibration (in-sample fit)``, ``pursuit``), ``behavioural`` (one row per AOI trial and side)
or ``prediction`` (a variant that could not run). ``side`` is ``reference`` or the prediction
variant. Every row that is not ``ok`` carries its reason.

``runs/<id>/comparisons.csv`` pairs behavioural measures (``analysis.compare.COMPARISON_COLUMNS``).
"""

MEASUREMENT_COLUMNS = [
    "participant",
    "session",
    "family",
    "side",
    "trial",  # AOI trial key (b<block>t<trial>) or spatial scope
    "condition",
    "metric",
    "value",
    "unit",
    "outcome",  # ok | no_response | uncertain | undefined | excluded | unavailable
    "reason",
    "n",  # frames behind a spatial value
]
