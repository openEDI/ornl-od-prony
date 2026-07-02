# OD demo datasets — choosing which one the Player loads

These are real oscillation events, all 10 Hz PMU frequency. They are mounted into the running
container at `/components/ornl-od/data/`, so any of them can drive an OD run.

## How to choose a dataset in the UI

1. Open **Saved Configs → "ORNL OD (Prony) — ERCOT 10 Hz"** and load it onto the canvas.
2. Click the **Player** node → in the right-hand **Properties** panel edit two fields:
   - **Filename** → the full path of the dataset you want (see table below), e.g.
     `/components/ornl-od/data/ERCOT_OscillationEvent_20250425.csv`
   - **Number Of Timesteps** → set to that file's row count (see table) so the whole
     event plays. (Leave the rest as-is: `sample_rate_hz=10`, `run_freq_time_step=0.1`
     — every dataset here is 10 Hz.)
3. Click **Run**, then view the `recorder_events` output.

## Available datasets

| Filename (under `/components/ornl-od/data/`) | Grid | PMU channels | Dominant freq | Number Of Timesteps |
|---|---|---|---|---|
| `ERCOT_OscillationEvent_20250208.csv` **(template default)** | ERCOT | 1 (single) | 0.50 Hz | 2401 |
| `ERCOT_OscillationEvent_20250425.csv` | ERCOT | 1 (single) | 0.50 Hz | 3601 |
| `ERCOT_OscillationEvent_20250428.csv` | ERCOT | 1 (single) | 0.50 Hz | 3001 |
| `ERCOT_OscillationEvent_20250909.csv` | ERCOT | 1 (single) | 0.50 Hz | 2401 |
| `EI_OscillationEvent_20110427.csv` | EI | 3 (multi-PMU) | 0.60 Hz | 370 |
| `EI_OscillationEvent_20190111.csv` | EI | 3 (multi-PMU) | 0.24 Hz | 2470 |
| `EI_OscillationEvent_20241101.csv` | EI | 3 (multi-PMU) | 0.16 Hz | 1229 |
| `WECC_OscillationEvent_20150905.csv` | WECC | 3 (multi-PMU) | 0.42 Hz | 18320 |
| `WECC_OscillationEvent_20230920.csv` | WECC | 3 (multi-PMU) | 0.20 Hz | 3600 |
| `WECC_OscillationEvent_20231101.csv` | WECC | 3 (multi-PMU) | 0.23 Hz | 1000 |
| `WECC_OscillationEvent_20250812.csv` | WECC | 3 (multi-PMU) | 0.29 Hz | 2410 |

## Notes

- **Single-PMU vs multi-PMU:** the 4 ERCOT events are single-channel (the proven-safe
  path). The EI and WECC events are 3-channel — running them also exercises OD's
  multi-PMU voting (still being validated end-to-end), so treat their results as a
  first look at multi-PMU rather than a finished case.
- **`WECC_OscillationEvent_20150905.csv` is long** (18320 rows ≈ 30 min of data) — that
  run will take a while; pick a shorter file first if you just want a quick demo.
- Each CSV has a matching `*.csv_metadata.json` sidecar (`{"units":"hertz"}`) the Player
  reads automatically — don't remove it.
- Dominant frequencies are approximate modal estimates; OD reporting e.g. 0.49 Hz
  vs 0.50 Hz is agreement, not error.
