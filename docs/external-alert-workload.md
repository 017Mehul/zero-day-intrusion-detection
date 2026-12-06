# External replay: alert workload

Use a labeled capture with the same feature schema and your own trusted local model artifacts:

```sh
python scripts/validate_external_dataset.py --data path/to/held_out.csv --output logs/external_validation.json --timestamp-column timestamp
```

The report adds total alerts, false alerts, missed non-benign flows, and false alerts per 1,000 flows. If all supplied capture timestamps are timezone-aware ISO 8601, it also reports false alerts per **occupied UTC clock hour**. It does not assume gaps represent quiet traffic, and it omits this rate when any supplied timestamp lacks a timezone or cannot be parsed. Omit the timestamp option if unavailable. Labels come from the external dataset, not from model predictions.

These values require a labeled, independent capture and are not a claim of production performance. Compare alert volume with accuracy, detection rate, and the operational capacity of the team that reviews alerts.
