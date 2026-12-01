#!/usr/bin/env bash
# Run the Auroral Boundary Correction workflow for one event.
# Edit the paths and event settings below, then run from the repository root:
#     bash examples/run_event.sh
# Step 4 (the correction builder) is not included yet; this script stops
# before Step 5 if its output folders are missing.
set -euo pipefail

# ---- Paths for your installation -----------------------------------------
FTA_MODEL="/absolute/path/to/fta_model_aual.py"
FTA_INPUTS="/absolute/path/to/inputs_aual"
INDEX_FILE="/absolute/path/to/supermag_indices.txt"
SSUSI_ROOT="/absolute/path/to/f18/apl/edr-aur"
SSJ5_GLOB="/absolute/path/to/ssj5/dms_20120112*_18e*.hdf5"
BOUNDARY_PICKLE="/absolute/path/to/chisham_bls_smagAE.pkl"

# ---- Event (Event 4 shown) -------------------------------------------------
TAG=20120112_1530_1930
START="2012-01-12 15:30"
END="2012-01-12 19:30"

export MPLBACKEND=Agg
S=scripts

# Step 1: DMSP boundaries
python "$S/extract_dmsp_boundaries.py" --start "$START" --end "$END" \
  --ssusi-root "$SSUSI_ROOT" --ssj5-glob "$SSJ5_GLOB" --out "DMSP_$TAG"

# Step 2: FTA boundary time series
python "$S/run_fta_time_series.py" --index "$INDEX_FILE" --start "$START" --end "$END" \
  --cadence 5 --fta "$FTA_MODEL" --inputs "$FTA_INPUTS" --output "FTA_TimeRuns_$TAG"

# Step 3: correlations (independent of the event; run once and reuse)
for PRODUCT in EPB_circle OCB_circle; do
  OUT="MLT_R_circular_${PRODUCT%%_*}"
  [ -f "$OUT/${PRODUCT}_all_MLT_pair_R_values.csv" ] || \
    python "$S/mlt_boundary_correlations.py" --input "$BOUNDARY_PICKLE" \
      --product "$PRODUCT" --output "$OUT"
done

# Step 4: run the correction builder here, writing FTA_${TAG}_EPB and FTA_${TAG}_OCB.
for EDGE in EPB OCB; do
  if [ ! -f "FTA_${TAG}_${EDGE}/corrected_boundaries.csv" ]; then
    echo "Missing FTA_${TAG}_${EDGE}/corrected_boundaries.csv; run Step 4 first." >&2
    exit 1
  fi
done

# Step 5: figures
python "$S/plot_combined_boundaries.py" --root . --tag "$TAG"
python "$S/plot_combined_aurora.py" --root . --tag "$TAG" \
  --fta "$FTA_MODEL" --inputs "$FTA_INPUTS" --output FTA_combined_aurora_with_shifts
