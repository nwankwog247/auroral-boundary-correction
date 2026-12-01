#!/usr/bin/env python3
"""Step 2: Run the FTA auroral model as a time series and save its boundaries.

FTA is the empirical auroral precipitation model driven by the AU and AL
electrojet indices. It is not included in this repository: pass the path
to your copy of ``fta_model_aual.py`` with ``--fta`` and its coefficient
directory with ``--inputs``.

For every model time on a regular grid, the script
  1. samples AU and AL from the index file (nearest record within
     ``--tolerance`` minutes; times without valid drivers are skipped),
  2. runs FTA to obtain the gridded energy flux,
  3. separately obtains FTA's original pre-grid LBHL and LBHS boundary
     arrays. The first latitude column is the equatorward edge and the last
     is the poleward edge, at every model MLT,
  4. draws polar energy flux maps, 12 times per figure.

Index input
-----------
SuperMAG text (whitespace separated, header lines ignored)::

    year month day hour min sec SME SML SMU

SMU is used as the FTA AU input and SML as the AL input. SME is read but
not used. The SuperMAG missing value 999999 is treated as missing.

CSV: a timestamp column (Date_UTC, UTC, Time, time, Date, timestamp, ...)
plus either AU and AL or SMU and SML. If both pairs are present, AU/AL take
precedence. 999999 is treated as missing here as well.

Outputs (in ``--output``)
-------------------------
FTA_time_dependent_boundaries.csv
    One row per model time and MLT. Columns: UTC, Input_AU, Input_AL
    (sampled drivers), FTA_AU, FTA_AL (drivers after FTA's own limiting),
    MLT, LBHL_equatorward_MLAT, LBHL_poleward_MLAT, LBHS_equatorward_MLAT,
    LBHS_poleward_MLAT. Consumed by the correction builder (Step 4).
FTA_time_series_summary.csv
    One row per model time: input and used AU/AL, AE, hemispheric power
    (GW), and whether FTA limited the inputs.
FTA_12panel_<start>_to_<end>_UT.png
    Polar energy flux maps (00 MLT at the bottom, 12 MLT at the top).

Required FTA module interface
-----------------------------
``DataDir`` (set by this script), ``calc_fta_aual(AU, AL)`` returning a
dict with ``mlats``, ``mlts``, ``eflux``, ``au``, ``al``, ``ae`` and
``limited``; ``calculate_hemispheric_power``; and the internals used to
reproduce the pre-grid boundaries: ``limit_aual``, ``get_factors_iaual``,
``ALSplit``, ``adjust_width`` and ``adjust_offset``.

Example
-------
    python run_fta_time_series.py \\
        --index indices_20120112.txt \\
        --start "2012-01-12 15:30" --end "2012-01-12 19:30" --cadence 5 \\
        --fta /path/to/fta_model_aual.py --inputs /path/to/inputs_aual \\
        --output FTA_TimeRuns_20120112_1530_1930
"""

import argparse
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUPERMAG_MISSING = 999999
PANELS_PER_FIGURE = 12
CSV_TIME_COLUMNS = ["Date_UTC", "Datetime", "DateTime", "datetime", "DATE_UTC", "UTC",
                    "Time", "time", "Date", "date", "timestamp", "Timestamp"]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_fta_module(filename, data_dir):
    """Import fta_model_aual.py from a path and point it at its coefficients."""
    filename = os.path.abspath(filename)
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"FTA model not found: {filename}")
    spec = importlib.util.spec_from_file_location("fta_model", filename)
    fta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fta)
    fta.DataDir = os.path.abspath(data_dir) + os.sep
    return fta


def _finish_index_table(df):
    """Drop missing drivers, sort, de-duplicate, and index by UTC."""
    for column in ("FTA_AU", "FTA_AL"):
        df.loc[df[column] == SUPERMAG_MISSING, column] = np.nan
    df = df[df.FTA_AU.notna() & df.FTA_AL.notna()].copy()
    return df.sort_values("UTC").drop_duplicates(subset="UTC").set_index("UTC")


def read_supermag_text(filename):
    """Parse SuperMAG whitespace text; return None if no data rows are found."""
    rows = []
    skip = ("#", "=", "<")
    with open(filename) as f:
        for line in f:
            line = line.strip()
            lower = line.lower()
            if (not line or line.startswith(skip) or lower.startswith("supermag")
                    or lower.startswith("utc interval") or lower.startswith("missing")):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue
            try:
                stamp = [int(v) for v in parts[:6]]
                sme, sml, smu = (float(v) for v in parts[6:9])
            except ValueError:
                continue
            rows.append(dict(zip(["year", "month", "day", "hour", "minute", "second"], stamp),
                             SME=sme, SML=sml, SMU=smu))
    if not rows:
        return None

    df = pd.DataFrame(rows)
    df["UTC"] = pd.to_datetime(df[["year", "month", "day", "hour", "minute", "second"]], utc=True)
    for column in ("SME", "SML", "SMU"):
        df.loc[df[column] == SUPERMAG_MISSING, column] = np.nan
    df["FTA_AU"] = df["SMU"]
    df["FTA_AL"] = df["SML"]
    print("Detected SuperMAG text format. FTA drivers: SMU -> AU, SML -> AL")
    return _finish_index_table(df)


def read_index_csv(filename):
    """Parse a CSV index file with AU/AL or SMU/SML columns."""
    df = pd.read_csv(filename, comment="#")
    df.columns = [str(c).strip() for c in df.columns]
    time_col = next((c for c in CSV_TIME_COLUMNS if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"Could not identify a UTC time column; expected one of {CSV_TIME_COLUMNS}")
    df["UTC"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df = df[df.UTC.notna()].copy()

    if {"AU", "AL"} <= set(df.columns):
        upper, lower = "AU", "AL"
    elif {"SMU", "SML"} <= set(df.columns):
        upper, lower = "SMU", "SML"
    else:
        raise ValueError("Could not find AU/AL or SMU/SML columns.")
    df["FTA_AU"] = pd.to_numeric(df[upper], errors="coerce")
    df["FTA_AL"] = pd.to_numeric(df[lower], errors="coerce")
    print(f"Detected CSV format. FTA drivers: {upper} -> AU, {lower} -> AL")
    return _finish_index_table(df)


def read_index_file(filename):
    """Read SuperMAG text if possible, otherwise CSV."""
    filename = os.path.abspath(filename)
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Index file not found: {filename}")
    print(f"\nReading geomagnetic indices: {filename}")
    df = read_supermag_text(filename)
    if df is None:
        df = read_index_csv(filename)
    if df.empty:
        raise ValueError("No valid AU/AL records in the index file.")
    print(f"Records: {len(df)}  ({df.index.min()} to {df.index.max()})")
    return df


def make_time_grid(df, start_time, end_time, cadence_minutes):
    """Regular UTC grid; defaults to the full index span."""
    start = df.index.min() if start_time is None else pd.to_datetime(start_time, utc=True)
    end = df.index.max() if end_time is None else pd.to_datetime(end_time, utc=True)
    if start < df.index.min():
        raise ValueError(f"Requested start {start} is earlier than the first index time {df.index.min()}.")
    if end > df.index.max():
        raise ValueError(f"Requested end {end} is later than the last index time {df.index.max()}.")
    if end < start:
        raise ValueError("End time is earlier than start time.")
    return pd.date_range(start=start, end=end, freq=f"{cadence_minutes}min")


def sample_indices(df, requested_times, tolerance_minutes=2):
    """Nearest index record within the tolerance (no averaging); NaN if none."""
    result = df[["FTA_AU", "FTA_AL"]].reindex(
        requested_times, method="nearest", tolerance=pd.Timedelta(minutes=tolerance_minutes))
    result.index.name = "UTC"
    return result


# ---------------------------------------------------------------------------
# FTA boundaries
# ---------------------------------------------------------------------------

def get_fta_boundaries(fta, au, al):
    """Reproduce FTA's pre-grid LBHL and LBHS boundary arrays.

    This repeats the steps FTA applies before gridding: limit the drivers,
    get the band factors, adjust the band widths, and resolve overlaps
    between the LBHL and LBHS bands. Each returned latitude array has MLT
    rows and latitude columns.
    """
    au_used, al_used = fta.limit_aual(au, al)
    mlts0, mlats0_l, _ = fta.get_factors_iaual(au_used, al_used, "lbhl", fta.ALSplit)
    _, mlats0_s, _ = fta.get_factors_iaual(au_used, al_used, "lbhs", fta.ALSplit)
    mlats0_l = fta.adjust_width(mlats0_l)
    mlats0_s = fta.adjust_width(mlats0_s)

    # Two overlap corrections, in the same order as FTA.
    overlap = (mlats0_s[:, 0] - mlats0_l[:, -1]) >= -0.25 / 20.0
    if overlap.any():
        mlats0_l, mlats0_s = fta.adjust_offset(mlts0, mlats0_l, mlats0_s, overlap)
    overlap = (mlats0_l[:, 0] - mlats0_s[:, -1]) >= -0.25 / 20.0
    if overlap.any():
        mlats0_l, mlats0_s = fta.adjust_offset(mlts0, mlats0_l, mlats0_s, overlap)
    return mlts0, mlats0_l, mlats0_s, au_used, al_used


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def draw_polar_panel(ax, mlts, mlats, eflux, levels):
    """Filled contours of energy flux; radius is 90 - MLAT."""
    mlats = np.asarray(mlats, dtype=float)
    mlts = np.asarray(mlts, dtype=float)
    if mlts.ndim == 1:                       # one MLT per row -> full grid
        mlts = np.broadcast_to(mlts[:, None], mlats.shape)
    theta = mlts * np.pi / 12
    radius = 90.0 - mlats
    # Close the oval by repeating the first MLT row one full turn later.
    theta_wrap = np.concatenate((theta, theta[:1] + 2 * np.pi), axis=0)
    radius_wrap = np.concatenate((radius, radius[:1]), axis=0)
    eflux_wrap = np.concatenate((eflux, eflux[:1]), axis=0)
    contour = ax.contourf(theta_wrap, radius_wrap, eflux_wrap, levels=levels,
                          cmap="inferno", extend="max")
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(1)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels(["00", "03", "06", "09", "12", "15", "18", "21"], fontsize=7)
    ax.set_rmax(40)
    ax.set_rticks([10, 20, 30, 40])
    ax.set_yticklabels(["80°", "70°", "60°", "50°"], fontsize=6)
    ax.grid(alpha=0.35)
    return contour


def make_panel_figure(records, output_dir, figure_number):
    """Save up to 12 maps in a 3 x 4 grid with one shared colour bar."""
    maxima = [np.nanmax(r["eflux"]) for r in records]
    maxima = [m for m in maxima if np.isfinite(m)]
    vmax = max(maxima) if maxima else 1.0
    vmax = vmax if vmax > 0 else 1.0
    levels = np.linspace(0.0, vmax, 31)

    fig, axes = plt.subplots(3, 4, figsize=(14, 11), subplot_kw={"projection": "polar"})
    axes = axes.ravel()
    for ax, record in zip(axes, records):
        draw_polar_panel(ax, record["mlts"], record["mlats"], record["eflux"], levels)
        ax.set_title(f"{record['timestamp']:%H:%M} UT\n"
                     f"AU={record['input_au']:.0f}, AL={record['input_al']:.0f} nT",
                     fontsize=9, pad=10)
    for ax in axes[len(records):]:
        ax.set_visible(False)

    fig.suptitle("FTA Time-Dependent Auroral Energy Flux", fontsize=15, y=0.97)
    fig.subplots_adjust(left=0.04, right=0.88, bottom=0.05, top=0.90, wspace=0.30, hspace=0.35)
    mappable = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0.0, vmax), cmap="inferno")
    cbar = fig.colorbar(mappable, cax=fig.add_axes([0.91, 0.20, 0.018, 0.60]))
    cbar.set_label("Energy Flux\n(erg cm$^{-2}$ s$^{-1}$)", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    start, end = records[0]["timestamp"], records[-1]["timestamp"]
    outfile = os.path.join(output_dir, f"FTA_12panel_{start:%Y%m%d_%H%M}_to_{end:%H%M}_UT.png")
    fig.savefig(outfile, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure {figure_number:03d}: {outfile}")
    return outfile


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True, help="SuperMAG text or CSV index file")
    parser.add_argument("--start", default=None, help="UTC start (default: first index time)")
    parser.add_argument("--end", default=None, help="UTC end, inclusive (default: last index time)")
    parser.add_argument("--cadence", type=int, default=5, help="Model cadence in minutes")
    parser.add_argument("--tolerance", type=float, default=2,
                        help="Maximum minutes between a model time and its index record")
    parser.add_argument("--fta", default="fta_model_aual.py", help="Path to fta_model_aual.py")
    parser.add_argument("--inputs", default="inputs_aual", help="FTA coefficient directory")
    parser.add_argument("--output", default="FTA_TimeRuns", help="Output directory")
    args = parser.parse_args()
    if args.cadence < 1 or args.tolerance < 0:
        parser.error("cadence must be positive and tolerance nonnegative")

    os.makedirs(args.output, exist_ok=True)
    fta = load_fta_module(args.fta, args.inputs)
    print(f"FTA coefficient directory: {fta.DataDir}")

    indices = read_index_file(args.index)
    times = make_time_grid(indices, args.start, args.end, args.cadence)
    sampled = sample_indices(indices, times, args.tolerance)
    print(f"\nModel times: {len(times)} from {times[0]} to {times[-1]} every {args.cadence} min")

    summary_rows, boundary_rows, plot_records = [], [], []
    figure_number = 0
    for number, timestamp in enumerate(times, start=1):
        au, al = sampled.loc[timestamp, ["FTA_AU", "FTA_AL"]]
        progress = f"[{number:04d}/{len(times):04d}] {timestamp:%Y-%m-%d %H:%M} UT"
        if pd.isna(au) or pd.isna(al):
            print(f"{progress}  NO INDEX DATA (skipped)")
            continue
        au, al = float(au), float(al)
        print(f"{progress}  AU={au:7.1f}  AL={al:7.1f}")

        result = fta.calc_fta_aual(au, al)
        hp = fta.calculate_hemispheric_power(result["mlats"], result["mlts"], result["eflux"])
        mlts0, lbhl, lbhs, boundary_au, boundary_al = get_fta_boundaries(fta, au, al)

        for i, mlt in enumerate(mlts0[:, 0]):
            boundary_rows.append({
                "UTC": timestamp.isoformat(),
                "Input_AU": au, "Input_AL": al,
                "FTA_AU": boundary_au, "FTA_AL": boundary_al,
                "MLT": mlt,
                "LBHL_equatorward_MLAT": lbhl[i, 0], "LBHL_poleward_MLAT": lbhl[i, -1],
                "LBHS_equatorward_MLAT": lbhs[i, 0], "LBHS_poleward_MLAT": lbhs[i, -1],
            })
        summary_rows.append({
            "UTC": timestamp.isoformat(), "Input_AU": au, "Input_AL": al,
            "FTA_used_AU": result["au"], "FTA_used_AL": result["al"], "AE": result["ae"],
            "HemisphericPower_GW": hp, "FTA_limited": result["limited"],
        })
        plot_records.append({"timestamp": timestamp, "input_au": au, "input_al": al,
                             "mlts": result["mlts"], "mlats": result["mlats"],
                             "eflux": result["eflux"]})
        if len(plot_records) == PANELS_PER_FIGURE:
            figure_number += 1
            make_panel_figure(plot_records, args.output, figure_number)
            plot_records = []

    if plot_records:
        figure_number += 1
        make_panel_figure(plot_records, args.output, figure_number)

    summary_file = os.path.join(args.output, "FTA_time_series_summary.csv")
    boundary_file = os.path.join(args.output, "FTA_time_dependent_boundaries.csv")
    pd.DataFrame(summary_rows).to_csv(summary_file, index=False)
    pd.DataFrame(boundary_rows).to_csv(boundary_file, index=False)

    print(f"\nFTA time steps created: {len(summary_rows)} of {len(times)} requested")
    print(f"Figures created: {figure_number}")
    print(f"Summary CSV:  {os.path.abspath(summary_file)}")
    print(f"Boundary CSV: {os.path.abspath(boundary_file)}")


if __name__ == "__main__":
    main()
