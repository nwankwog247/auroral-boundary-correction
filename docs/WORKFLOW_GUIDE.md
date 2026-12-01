# Auroral Boundary Correction Model: Workflow Guide

## Purpose and scope

This guide describes the Python workflow used to build an observation-anchored correction to the FTA auroral model. DMSP F18 SSUSI and SSJ5 observations of the auroral boundaries are used to correct both edges of the FTA auroral oval:

* the **equatorward** edge, using correlations of the historical `EPB_circle` product, and
* the **poleward** edge, using correlations of the historical `OCB_circle` product.

The study uses the seven winter substorm intervals below. They are defined once in `scripts/events.py` and shared by Steps 4 and 5. Every script also accepts any other interval.

| Event | Tag (folder name) | UTC interval |
| :--- | :--- | :--- |
| 1 | `20111107_0330_0730` | 2011-11-07 03:30 to 07:30 |
| 2 | `20111207_1730_2130` | 2011-12-07 17:30 to 21:30 |
| 3 | `20111208_1530_1930` | 2011-12-08 15:30 to 19:30 |
| 4 | `20120112_1530_1930` | 2012-01-12 15:30 to 19:30 |
| 5 | `20120112_2030_0030` | 2012-01-12 20:30 to 2012-01-13 00:30 |
| 6 | `20120120_1530_1930` | 2012-01-20 15:30 to 19:30 |
| 7 | `20120121_2200_0130` | 2012-01-21 22:00 to 2012-01-22 01:30 |

The tag is `<start YYYYmmdd_HHMM>_<end HHMM>` and names the correction output folders `FTA_<tag>_EPB` and `FTA_<tag>_OCB`.

The workflow first estimates how boundary latitude varies together across magnetic local time (MLT) sectors under different activity conditions. It then uses those correlations to spread the difference between an observed DMSP boundary and the original FTA boundary to other MLT sectors. Finally, it remaps the FTA auroral energy flux so that both edges follow the corrected boundaries.

This is a research workflow. The guide documents the current implementation, including its assumptions and limitations. It does not establish independent predictive skill. It also does not make the threshold-based DMSP poleward edge identical to the physical open/closed field line boundary.

## 1. Components

| Step | Script | Main input | Main output |
| :--- | :--- | :--- | :--- |
| 1 | `scripts/extract_dmsp_boundaries.py` | SSUSI NetCDF and SSJ5 HDF5 files | `all_event_boundary_crossings.csv` |
| 2 | `scripts/run_fta_time_series.py` | Geomagnetic indices, FTA module and coefficients | `FTA_time_dependent_boundaries.csv` |
| 3 | `scripts/mlt_boundary_correlations.py` (run once for `EPB_circle`, once for `OCB_circle`) | Historical boundary and index pickle | `<product>_all_MLT_pair_R_values.csv` |
| 4 | `scripts/run_corrections.py` (run with `--edge equatorward` and `--edge poleward`), which calls the correction builder (**builder not yet in this repository**, see Section 7) | Outputs of Steps 1 to 3 | `FTA_<tag>_EPB/` and `FTA_<tag>_OCB/` folders |
| 5a | `scripts/plot_combined_boundaries.py` | Both Step 4 folders | Boundary-only overlay figures |
| 5b | `scripts/plot_combined_aurora.py` | Both Step 4 folders, FTA module and coefficients | Remapped energy flux figures |

```
 SSUSI + SSJ5 ──► Step 1 ─────────────────────────┐
 AU/AL indices + FTA ──► Step 2 ──────────────────┤
 Historical boundaries ──► Step 3 (EPB_circle) ───┼──► Step 4 (equatorward) ──► FTA_<tag>_EPB ─┐
                         └► Step 3 (OCB_circle) ──┴──► Step 4 (poleward) ─────► FTA_<tag>_OCB ─┴─► Step 5a, 5b
```

### Script names in earlier versions

| Earlier name | Current name | Notes |
| :--- | :--- | :--- |
| `dmsp_ssusi_ssj5_20110820_substorm_6panel.py` | `extract_dmsp_boundaries.py` | Interval is now `--start/--end`, not hardcoded |
| `run_fta_time_series24_august20.py` | `run_fta_time_series.py` | Same output files and columns |
| `MLT_R_circular_equatorward.py`, `MLT_R_circular_poleward.py` | `mlt_boundary_correlations.py` | One script, `--product` selects the boundary |
| `build_fta_dmsp_correction_epb_7_events_dmspmarker.py`, `build_fta_dmsp_correction_ocb_7_events_dmspmarker.py` | `run_corrections.py` | One script, `--edge` selects the boundary; inputs found by configurable path patterns |
| `plot_combined_epb_ocb_events.py` | `plot_combined_boundaries.py` | Same figures; all seven events; adds `--tag` |
| `plot_combined_aurora_with_shifts.py` (earlier `plot_corrected_aurora_with_shifts.py`) | `plot_combined_aurora.py` | Joint EPB + OCB remapping; adds `--tag` |

## 2. Terms and coordinate conventions

| Term | Meaning in this workflow |
| :--- | :--- |
| FTA | The auroral model provided by `fta_model_aual.py` and its coefficient files (not distributed here) |
| DMSP | Defense Meteorological Satellite Program |
| SSUSI | Special Sensor Ultraviolet Spectrographic Imager |
| SSJ5 | DMSP in situ particle instrument |
| MLT | Magnetic local time in hours, periodic over 24 hours |
| MLAT | Magnetic latitude in degrees |
| EPB_circle | Historical fitted equatorward boundary product; used for the equatorward correlations |
| OCB_circle | Historical fitted poleward boundary product; used for the poleward correlations |
| AU and AL | Upper and lower auroral electrojet indices, or legacy field names carrying the SuperMAG equivalents |
| SMU, SML, SME | SuperMAG upper, lower, and total electrojet indices |
| LBHL and LBHS | FTA long and short Lyman–Birge–Hopfield band boundary representations |

All times are UTC. Activity indices are in nT. MLT is in hours. Unless a column says otherwise, boundary latitudes passed between steps are magnitudes (|MLAT|, 0 to 90°). DMSP crossing files keep signed MLAT (negative in the south).

Every polar figure uses the same orientation: 00 MLT at the bottom, 06 on the right, 12 at the top, 18 on the left. In auroral figures the radius is 90° − |MLAT|.

## 3. Set up the environment

```bash
git clone <repository-url>
cd auroral-boundary-correction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists numpy, pandas, scipy, matplotlib, netCDF4 and h5py. netCDF4 and h5py are only needed for Step 1. Install any further packages your copy of `fta_model_aual.py` imports. No lockfile of tested versions is provided.

Set paths for your installation:

```bash
export FTA_MODEL="/absolute/path/to/fta_model_aual.py"
export FTA_INPUTS="/absolute/path/to/inputs_aual"
export INDEX_FILE="/absolute/path/to/supermag_indices_201201.txt"
export SSUSI_ROOT="/absolute/path/to/f18/apl/edr-aur"      # holds 2012/012/*.NC, ...
export SSJ5_DIR="/absolute/path/to/ssj5"
export BOUNDARY_PICKLE="/absolute/path/to/chisham_bls_smagAE.pkl"
export MPLBACKEND=Agg
```

The examples below use Event 4. For the other events, change the interval and the tag. `examples/run_event.sh` runs all steps for one event.

```bash
TAG=20120112_1530_1930
START="2012-01-12 15:30"
END="2012-01-12 19:30"
```

## 4. Step 1: Extract DMSP boundaries

```bash
python scripts/extract_dmsp_boundaries.py \
  --start "$START" --end "$END" \
  --ssusi-root "$SSUSI_ROOT" \
  --ssj5-glob "$SSJ5_DIR/dms_20120112*_18e*.hdf5" \
  --out DMSP_$TAG \
  --match-minutes 20 --max-panels 6 --ncols 3
```

`--ssusi-root` may point at the year folder (`.../edr-aur/2012`) or its parent (`.../edr-aur`). The script reads every day-of-year folder the interval touches, so an event that crosses midnight, such as Event 5, picks up both days. For an SSJ5 event that crosses midnight, make the glob cover both dates.

### SSUSI extraction

| Setting (constant in the script) | Value |
| :--- | :--- |
| Flux threshold, `THRESHOLD` | 1.0 in the SSUSI file units |
| Minimum latitude magnitude, `MIN_LAT` | 45° |
| MLT sector width, `MLT_STEP` | 0.5 hour |
| Latitude bin width, `LAT_STEP` | 0.25° |
| Minimum pixels in an MLT sector | 5 |
| Minimum consecutive above-threshold latitude bins | 2 |

In each MLT sector the script computes the median flux in each latitude bin, finds contiguous above-threshold runs, and keeps the run with the largest summed median flux. The first and last bin centres are the equatorward and poleward edges. The boundary time is the median time of the above-threshold pixels in that edge bin, not the image mid time.

SSUSI stores pixel UT as time of day. If a pass crosses 00 UTC, pixels after midnight are assigned to the next day.

### SSJ5 extraction

The script reads `mlat`, `mlt`, `el_i_ener` and timestamps, and converts the flux as

```text
flux = el_i_ener * 1.6002e-12 * 4*pi
```

This is eV to erg times 4π sr, as in the original analysis. Check the solid-angle factor against your own convention before comparing absolute fluxes with other work. The same threshold of 1.0 is applied to this converted flux.

Passes are found as peaks in |MLAT| above 70°, at least 600 samples apart. The script searches 600 samples on either side of each peak. These are sample counts, not durations, so check the cadence of other datasets. On each side, the first and last above-threshold samples are the candidate edges, ordered by |MLAT|. Unlike the SSUSI method, the precipitation between them is not required to be contiguous, so inspect passes with gaps or multiple precipitation regions.

Only SSJ5 pairs whose two crossings both fall inside the interval are kept. Individual crossing times are preserved.

### Outputs

| Output | Contents |
| :--- | :--- |
| `all_event_boundary_crossings.csv` | All crossings in the interval; read by Step 4 |
| `SSUSI_boundaries.csv`, `SSJ5_boundaries.csv` | Subsets by instrument |
| `matched_panels.csv` | SSJ5 passes paired with an SSUSI image for plotting |
| `DMSP_SSUSI_SSJ5_summary.png` | Up to `--max-panels` overlay panels |

Columns of the crossing files: `source`, `file`, `orbit`, `hemisphere`, `pair_id`, `edge`, `time`, `mlat`, `mlt`, `n_pixels`, `peak_flux`.

## 5. Step 2: Run the FTA boundary time series

```bash
python scripts/run_fta_time_series.py \
  --index "$INDEX_FILE" \
  --start "$START" --end "$END" --cadence 5 \
  --fta "$FTA_MODEL" --inputs "$FTA_INPUTS" \
  --output FTA_TimeRuns_$TAG
```

### Index handling

SuperMAG whitespace text is expected as

```text
year month day hour min sec SME SML SMU
```

SMU becomes the FTA AU input and SML the AL input. SME is read but not used. The missing value 999999 is removed.

For CSV input the script finds a timestamp column (`Date_UTC`, `UTC`, `Time`, `time`, `Date`, `timestamp`, and similar) and uses AU/AL if both exist, otherwise SMU/SML. AU/AL take precedence when both pairs exist. 999999 is treated as missing in CSV files too.

Each model time uses the nearest index record within `--tolerance` minutes (default 2). This is nearest-sample, not interval averaging. Model times without a valid record are skipped.

### Boundary extraction

At each model time the script runs FTA and separately reproduces FTA's original pre-grid LBHL and LBHS boundary arrays. It applies the same driver limiting, width adjustment and band-overlap corrections FTA applies internally. The first latitude column is the equatorward edge and the last is the poleward edge. These are model boundaries, not thresholds of the plotted flux image.

| Column | Meaning |
| :--- | :--- |
| `UTC`, `MLT` | Model time and MLT |
| `Input_AU`, `Input_AL` | Sampled drivers, before FTA limiting |
| `FTA_AU`, `FTA_AL` | Drivers after FTA limiting |
| `LBHL_equatorward_MLAT`, `LBHL_poleward_MLAT` | LBHL edges |
| `LBHS_equatorward_MLAT`, `LBHS_poleward_MLAT` | LBHS edges |

The script also writes `FTA_time_series_summary.csv`, with input and used drivers, AE, hemispheric power and the FTA limit flag. It draws polar flux figures with 12 times each.

A fully populated 5-minute grid from 15:30 to 19:30 **includes 49 timestamps**, not 48. Missing drivers can reduce that number, so treat the CSV contents as authoritative. Compare input and used indices in the summary: the activity bin for the correlations is chosen from `Input_AU` and `Input_AL`, not from the limited FTA values.

The FTA module must provide `DataDir`, `calc_fta_aual(AU, AL)` (returning `mlats`, `mlts`, `eflux`, `au`, `al`, `ae`, `limited`) and `calculate_hemispheric_power`. It must also provide the internals used for the pre-grid boundaries: `limit_aual`, `get_factors_iaual`, `ALSplit`, `adjust_width` and `adjust_offset`.

## 6. Step 3: Calculate MLT cross-correlations

Run once per boundary product:

```bash
python scripts/mlt_boundary_correlations.py --input "$BOUNDARY_PICKLE" \
  --product EPB_circle --output MLT_R_circular_EPB \
  --minimum-points 10 --minimum-complete-rows 50

python scripts/mlt_boundary_correlations.py --input "$BOUNDARY_PICKLE" \
  --product OCB_circle --output MLT_R_circular_OCB \
  --minimum-points 10 --minimum-complete-rows 50
```

The pickle must contain `AU`, `AL`, `time` and the requested product as a (time × MLT) array with at least 24 MLT columns; columns 0–23 are used. Only the requested product is loaded, so the equatorward and poleward products are never mixed.

### Activity bins and correlation rules

| | Bin edges (nT) |
| :--- | :--- |
| AU | 0, 50, 100, 150, 200, 250, 300, 350, 400, 500, 700, 1000 |
| \|AL\| | 0, 100, 200, 300 (rows with AL > 0 are excluded) |

A bin is used only if it has at least `--minimum-complete-rows` rows with all 24 MLT sectors finite. Within a used bin, each MLT pair needs only the two sectors to be finite at the same times: at least `--minimum-points` samples, and neither series constant. `AU_AL_coverage.csv` lists the row counts for every bin. Check it before changing the thresholds.

These bin edges must match the ones the Step 4 builder uses to look up R for an event.

### Outputs and circular interpretation

The file read by Step 4 is `<product>_all_MLT_pair_R_values.csv` with columns `AU_bin`, `AL_bin`, `MLT_i`, `MLT_j`, `N`, `R`. It includes both orderings of each off-diagonal pair and the diagonal. R is symmetric, and valid self-correlations are 1.

The script also writes R and N matrix CSVs (rows = target `MLT_j`, columns = reference `MLT_i`), circular matrix CSVs, circular heat maps and the coverage CSV.

In a circular plot, angle is the reference MLT and radius is the wrapped difference

```text
delta_MLT = ((MLT_j - MLT_i + 12) % 24) - 12        # -12 ... +11
```

The dashed identity ring is ΔMLT = 0. Earlier MLT lies inside it and later MLT outside. A 12-hour separation is shown as −12. Each wedge is centred on its MLT hour. **The radius is not latitude.**

## 7. Step 4: Build the FTA corrections (equatorward and poleward)

> **Status:** `run_corrections.py` is included, but the builder scripts it calls are not yet in this repository. Add `build_fta_dmsp_correction.py` (equatorward) and `build_fta_dmsp_correction_ocb.py` (poleward) to `scripts/`, or point to them with `--builder`.

The builder takes one event and one edge. It compares the DMSP crossings with the FTA edge at the matched FTA times, and spreads the differences to other MLT sectors using the correlation table for the event's activity bin. `scripts/run_corrections.py` runs the builder over many events and writes the folders Step 5 expects. Run it once per edge:

```bash
# Equatorward edge, EPB_circle correlations -> FTA_<tag>_EPB/
python scripts/run_corrections.py --edge equatorward --event 4 \
  --hemisphere N --band LBHL --drivers supermag --sources both

# Poleward edge, OCB_circle correlations -> FTA_<tag>_OCB/
python scripts/run_corrections.py --edge poleward --event 4 \
  --hemisphere N --band LBHL --drivers supermag --sources both
```

Leave out `--event` to run all seven events, or use `--start/--end` for one other interval. Add `--dry-run` to check that every input is found and print the builder commands without running them. Use the same hemisphere, band and drivers for both edges; Step 5 rejects mismatches. The driver definition must also match the one used for the correlation table.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--hemisphere` | `N` | Hemisphere the correction is applied to; use the matching correlation table |
| `--band` | `LBHL` | FTA band (`LBHL` or `LBHS`) |
| `--drivers` | `supermag` | Index definition for FTA and the correlation table (`supermag` or `aual`) |
| `--sources` | `both` | DMSP anchors: `both`, `SSUSI` or `SSJ5` |
| `--no-plots` | off | Skip the per-edge `boundary_comparison*.png` figures |

### Where the runner looks for inputs

Inputs are found with path patterns relative to `--root`. Patterns may use `{tag}`, `{product}` (`EPB` or `OCB`), `{start:...}` and `{end:...}` with datetime format codes, and `{end_tag}` (`HHMM`, or `YYYYmmdd_HHMM` when the event crosses midnight). Wildcards, including `**` for subfolders, are allowed, but each pattern must match exactly one file.

| Option | Default |
| :--- | :--- |
| `--fta-pattern` | `FTA_TimeRuns_{tag}/FTA_time_dependent_boundaries.csv` |
| `--dmsp-pattern` | `DMSP_{tag}/all_event_boundary_crossings.csv` |
| `--cc-pattern` | `MLT_R_circular_{product}/{product}_circle_all_MLT_pair_R_values.csv` |

For a different folder layout, change the patterns. For example, the DMSP batch output used in the original analysis is

```bash
--dmsp-pattern "DMSP_7_Substorm_Events/DMSP_{start:%Y%m%d_%H%M}_{end_tag}_6panel/all_event_boundary_crossings.csv"
```

Alternatively, `--events-file events.csv` takes a table with `start` and `end` columns and optional `fta`, `dmsp` and `cc_pairs` columns giving each event's input paths.

### What the builder is called with

```text
builder --fta-boundaries F --dmsp-crossings D --cc-pairs C --cc-boundary EDGE
        --cc-hemisphere H --drivers X --cc-drivers X --band B --sources S
        --start T0 --end T1 --output FTA_<tag>_<EPB|OCB> --no-plots
```

Settings not passed here, such as the minimum correlation sample size, the DMSP matching window and the maximum MLT gap, use the builder's own defaults.

### Files Step 5 reads from each builder folder

`corrected_boundaries.csv` (required):

| Column | Meaning |
| :--- | :--- |
| `time` | FTA model time (UTC) |
| `mlt` | MLT in [0, 24) |
| `hemisphere` | `N` or `S`, one value per file |
| `band` | `LBHL` or `LBHS`, one value per file |
| `boundary` | `equatorward` or `poleward`; both edges must be present |
| `lat` | Original FTA \|MLAT\| |
| `lat_final` | Corrected \|MLAT\|; equals `lat` on the edge that run did not correct |
| `smu`, `sml` | Drivers used for that time |
| `cc_product` (optional) | `EPB_circle` or `OCB_circle` |
| `correction_boundary` (optional) | `equatorward` or `poleward` |

The EPB and OCB folders for one event must contain identical `time`, `mlt`, `boundary`, `lat`, `smu` and `sml` values.

`observation_matches.csv` (optional; without it, no DMSP markers are drawn). Rows with `status == "matched"` are used, with columns `boundary`, `hemisphere`, `source` (`SSUSI` or `SSJ5`), `matched_fta_time`, `mlt` and `lat`.

## 8. Step 5: Plot the combined corrections

### 5a. Boundary overlays

```bash
python scripts/plot_combined_boundaries.py --root . --event 1 2 3 4 5 6 7
# or for any folder tag
python scripts/plot_combined_boundaries.py --root . --tag "$TAG"
```

Each panel shows the original (dashed) and corrected (solid) EPB edge in blue and OCB edge in orange, plus matched SSUSI (circles) and SSJ5 (triangles) crossings. The script plots six evenly spaced overview times plus every time with a matched crossing, six panels per page. A panel is labelled "Corrected edges cross" wherever the corrected equatorward edge lies poleward of the corrected poleward edge. Use `--epb-root` and `--ocb-root` if the two folders live under different parents. Figures go to `<root>/combined_boundary_plots/` unless `--output` is given.

### 5b. Remapped auroral energy flux

```bash
python scripts/plot_combined_aurora.py --root . --event 1 2 3 4 5 6 7 \
  --fta "$FTA_MODEL" --inputs "$FTA_INPUTS" \
  --output FTA_combined_aurora_with_shifts --every 1 --vmax 10
```

Use the same FTA module and coefficients as in Step 2. The script reruns FTA at each selected time with that time's `smu` and `sml`; it does not read a saved flux grid. `calc_fta_aual` must return `mlats` and `eflux` as two-dimensional arrays with MLT rows and latitude columns, and `mlts` either as one value per row or as a matching array constant along each row.

`--every N` plots every Nth time plus all times with matched crossings. Each figure shows the original FTA flux and edges (left) and the remapped flux with corrected edges (right). The title gives the peak shift of each edge and the MLT where it occurs.

#### Geometric remapping

At each MLT let `E` and `P` be the original equatorward and poleward |MLAT|, and `dE` and `dP` the corrections (`lat_final − lat`) from the EPB and OCB runs. Edge values and shifts are interpolated periodically in MLT onto the FTA grid. A grid latitude `L` moves to `L + s`:

```text
E <= L <= P :  s = dE + (dP - dE) * (L - E) / (P - E)
L <  E      :  s = dE * L / E                 # tapers to 0 at 0° MLAT
L >  P      :  s = dP * (90 - L) / (90 - P)   # tapers to 0 at 90°
```

The equatorward edge therefore moves by exactly `dE` and the poleward edge by `dP`. Latitudes between them are interpolated linearly, and flux values move with their grid points unchanged.

A time is skipped, with a message, if the corrected edges cross or touch on the boundary grid. The remapping raises an error if the original band has zero or negative width, a remapped latitude leaves [0°, 90°], or the latitude grid folds. The script exits with status 1 if any event fails, saves no figures, or skips a time.

## 9. Limitations and checks

* The DMSP poleward edge is a flux-threshold boundary. It is not the same as the open/closed field line boundary, although it is corrected with `OCB_circle` correlations.
* Correlations describe how boundaries co-vary in the historical record within an activity bin. They do not guarantee that a correction propagated across MLT is accurate for a given event.
* Detection thresholds and SSJ5 sample-count settings were chosen for F18 data and these events. Review them for other spacecraft or periods.
* FTA is limited to a range of AU/AL. Compare `Input_*` and `FTA_*` drivers in the Step 2 outputs.
* Check the Step 5a figures for crossing corrected edges before interpreting Step 5b figures.

## 10. Changes from the previous version of this guide

* The workflow now corrects **both** edges and combines them; the earlier guide described a poleward-only correction.
* Worked examples now use the seven 2011–2012 winter substorms instead of 20 August 2011. The events are defined once, in `scripts/events.py`.
* The two seven-event correction batch scripts were merged into `run_corrections.py`. Its comparison figures now display the panel title line break correctly; before, it appeared as a literal `\n`.
* The DMSP and FTA scripts take the interval on the command line instead of hardcoding it.
* The two correlation scripts were merged. The equatorward heat map now centres each wedge on its MLT hour, as the poleward version already did.
* SSUSI passes that cross 00 UTC are now decoded correctly. Previously the after-midnight pixels were dated to the wrong day and the file was rejected.
* CSV index files now treat 999999 as missing and drop records without drivers, as the SuperMAG text reader already did.
* The Step 1 summary figure is now named `DMSP_SSUSI_SSJ5_summary.png` (previously `..._6panel_summary.png`).
* The final plotter saves figures only. The earlier guide said it also wrote remapped grids and a shift summary, but the code does not.
