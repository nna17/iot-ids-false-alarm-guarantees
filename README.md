# Per-device and poisoning-safe false-alarm guarantees for IoT intrusion detection

Reproducibility package for the paper *Per-device and poisoning-safe false-alarm guarantees for IoT intrusion
detection: an agricultural case study* (N. A. Nouri and A. Naouri, under review at the Journal of Information
Security and Applications).

This package contains the code, the corrected Farm-Flow labels, the exact partitions, and the result files
behind every table and figure of the paper.

## Contents

| Path | What it is |
|---|---|
| `labels/farmflow_corrected_labels.csv.gz` | One row per re-extracted Farm-Flow record (bidirectional flow per connection-minute, ARP included): endpoints, ports, protocol, service, start/end time, the capture it came from (`capture_class`, `month`), the corrected `label`, and the `reason` for every exclusion (`background`, `collateral`, `botnet capture: attack traffic not identifiable`). `published_capture_label` is the label the published tables assign (the capture's class). |
| `labels/farmflow_label_summary.csv` | Corrected labels cross-tabulated against capture and capture folder. |
| `partitions/ciciiot2025_device_folds.csv` | Device of each CICIIoT2025 held-out fold (five folds). |
| `partitions/farmflow_month_folds.csv` | Capture month of each Farm-Flow held-out fold (three folds). |
| `code/` | All scripts, in the order below. |
| `results/` | JSON result files read by `make_results.py` and `make_figures.py`. |

`month` in the label file is the folder of the released capture. Partitions use the month read from the packet
timestamps (`ff_cache.py`), which differs for some folders; for example the `Normal/08_2022` capture was recorded
in September 2022.

## Data

- Farm-Flow (Ferreira et al., 2025): packet captures and the published flow table, from the dataset's public release.
- CICIIoT2025 / DataSense (Firouzi et al., 2025): per-device 1-s window tables, from the dataset's public release.
- Smart-Farm-IDS (Ileri, 2025; CC BY 4.0): https://github.com/kadirileri/Smart-Farm-IDS (used only in E1).

The raw data are not redistributed here; download them from their original sources.

## Pipeline

Farm-Flow:

```
python -I code/ff_inventory.py <farmflow raw dir>          # capture inventory and timestamps
python -I code/ff_extract.py <farmflow raw dir> cache/farmflow   # flow extraction from the captures
python code/ff_label.py cache/farmflow                       # labelling rules (Section 5.1)
python code/ff_cache.py cache/farmflow                       # feature protocol and shortcut audit
```

CICIIoT2025:

```
python code/d2_ciciiot2025_audit.py <ciciiot2025 raw dir> cache/ciciiot2025
```

Experiments (CICIIoT2025 shown; Farm-Flow uses `cache/farmflow/e1` with `FOLDS=3 NAME=farmflow`, and the
monitor scripts additionally `GAP_MS=1800000` and a 60 000 ms window):

```
python code/e1_shift.py cache/ciciiot2025 label2 results        # E1
python code/ff_audit.py cache/farmflow <Farm-Flows.csv> results  # E1 label audit (CLF=rf)
python code/e2_conformal.py cache/ciciiot2025 results            # E2
python code/e3_recal.py cache/ciciiot2025 results                # E3 recalibration
python code/e3_ablation.py cache/ciciiot2025 results             # E3 ablation, prospective baselines, coverage
python code/e3_monitor.py cache/ciciiot2025 results              # E3 change monitor
python code/e3_monitor_matched.py cache/ciciiot2025 results      # E3 monitors at matched false-trigger rate
python code/e4_alerts.py cache/ciciiot2025 results 10000,60000   # E4
python code/e3_adaptive.py cache/ciciiot2025 results             # E3c adaptive poisoning, self-training baseline
python code/e5_group_calib.py cache/ciciiot2025 results          # E2b device-level calibration
python code/e5b_group_tolerance.py cache/ciciiot2025 results     # E2b two-level rule
python code/e5c_simulation.py results                             # E2c simulated device populations
python code/e5a_temporal.py cache/ciciiot2025 results            # E5a measured temporal dependence
python code/e5b_diurnal_sim.py results                            # E5b simulated daily cycles, Mondrian, ACI
python code/e6_degradation.py cache/ciciiot2025 results          # E6 label-free checks for silent degradation
python code/e7_intervals.py                                       # E7 (reads results/) cluster-bootstrap intervals
python code/e8_smartfarm_temporal.py <Smart-Farm-IDS.csv> results  # E1 on Smart-Farm-IDS: random vs time splits
python code/make_results.py results <paper dir>/results_tables.tex
python code/make_figures.py results <paper dir>/figures
```

All random seeds are fixed in the scripts. Software used: Python 3.14, numpy 2.4.4, pandas 2.3.3,
scikit-learn 1.9.1, scipy 1.17.1, LightGBM 4.7.0, XGBoost 3.4.1, matplotlib 3.10.9; flow extraction uses dpkt.

## Licence and citation

Code: MIT licence (`LICENSE`). Corrected labels, partitions, and result files: CC BY 4.0 (`LICENSE-DATA`); the
labels are derived from the Farm-Flow captures, whose original terms also apply.

If you use this package, please cite the paper (full reference to be added on publication) and the datasets.
