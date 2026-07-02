# OEDISI Oscillation Detection Federate

Prony-based oscillation detection federate for OEDISI. Consumes a
stream of PMU frequency samples (one row per HELICS time grant) from the
`Player` component and publishes detected oscillation events.

## Build

```bash
pip install -e .
```

## Run

Reference scenario (Player -> ODComponent -> Recorder) in `scenarios/ornl_od_ercot.json`,
built with the full component set:

```bash
oedisi build --system scenarios/ornl_od_ercot.json --component-dict components.json
oedisi run
```

The Player replays a bundled PMU frequency event from `data/`; edit its `filename`
to run any of the 11 real EI / WECC / ERCOT events. Detected events are written by
the Recorder to `outputs/events.{feather,csv}`.

## Static inputs

See `component_definition.json` / `schema.json`. Exposed: `sample_rate_hz`,
`detection_window_sec`, `prony_window_sec`, `trigger_threshold` (threshold 1),
`detection_threshold2`, `detection_cooldown_sec`. The Prony model order is fixed
at 10 internally. `ground_truth_json` is an
optional input; when set, per-event performance metrics are logged during the run.

## Tests

```bash
pytest -q tests
```
