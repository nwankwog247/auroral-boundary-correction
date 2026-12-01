# Auroral Boundary Correction Model

Python workflow that corrects the equatorward and poleward edges of the FTA auroral oval model using DMSP F18 SSUSI and SSJ5 boundary observations. Corrections observed at a few MLT sectors are spread around the oval using historical cross-MLT correlations of fitted boundary latitudes. The FTA energy flux is then remapped to follow both corrected edges.

The full method, file formats, and assumptions are in **[docs/WORKFLOW_GUIDE.md](docs/WORKFLOW_GUIDE.md)**.

## Pipeline

| Step | Script | What it does |
| :--- | :--- | :--- |
| 1 | [`scripts/extract_dmsp_boundaries.py`](scripts/extract_dmsp_boundaries.py) | Finds auroral edges in SSUSI images and SSJ5 passes |
| 2 | [`scripts/run_fta_time_series.py`](scripts/run_fta_time_series.py) | Runs FTA through an interval and saves its LBHL/LBHS edges |
| 3 | [`scripts/mlt_boundary_correlations.py`](scripts/mlt_boundary_correlations.py) | Correlates historical `EPB_circle` / `OCB_circle` latitudes between MLT sectors |
| 4 | [`scripts/run_corrections.py`](scripts/run_corrections.py) | Propagates DMSP − FTA differences around the oval, once per edge |
| 5a | [`scripts/plot_combined_boundaries.py`](scripts/plot_combined_boundaries.py) | Overlays original and corrected edges with DMSP crossings |
| 5b | [`scripts/plot_combined_aurora.py`](scripts/plot_combined_aurora.py) | Remaps FTA energy flux to both corrected edges |

Every script documents itself: run it with `--help`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_fta_time_series.py --help
```

Edit the paths at the top of [`examples/run_event.sh`](examples/run_event.sh) and run it for one event.

## What you need separately

* **FTA model**: `fta_model_aual.py` and its coefficient directory (`inputs_aual`). These are not distributed here; pass their paths with `--fta` and `--inputs`.
* **DMSP data**: F18 SSUSI auroral EDR NetCDF files and SSJ5 HDF5 files.
* **Geomagnetic indices**: SuperMAG SME/SML/SMU text, or a CSV with AU/AL or SMU/SML.
* **Historical boundaries**: a pickle with `AU`, `AL`, `time`, `EPB_circle` and `OCB_circle` arrays.

## Study events

| Event | Tag | UTC interval |
| :--- | :--- | :--- |
| 4 | `20120112_1530_1930` | 2012-01-12 15:30–19:30 |
| 5 | `20120112_2030_0030` | 2012-01-12 20:30 – 01-13 00:30 |
| 6 | `20120120_1530_1930` | 2012-01-20 15:30–19:30 |

The events are defined in [`scripts/events.py`](scripts/events.py).

## Repository layout

```
scripts/     workflow scripts (Steps 1–5) and events.py (shared event table)
docs/        WORKFLOW_GUIDE.md
examples/    run_event.sh: one event end to end
```

## Citation and licence

Copyright (c) 2026 Onyinye Nwankwo-Omoloja. All rights reserved.

This code is public for transparency and review. You may read it, but you may
not use, copy, modify, or redistribute it, in whole or in part, without written
permission from the author. To request permission, open an Issue on this
repository or email: nwankwog@umich.edu.

If you use this workflow with permission, please cite:

<!-- paper title, authors, journal, year, DOI  -->

<!-- Add the paper or DOI to cite, the authors, and a LICENSE file before publishing. -->
