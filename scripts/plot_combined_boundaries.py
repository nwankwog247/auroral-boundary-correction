#!/usr/bin/env python3
"""Step 5a: Overlay the EPB (equatorward) and OCB (poleward) corrections.

For each event, this script reads the two correction outputs written by
the builder (Step 4), one for the equatorward edge and one for the
poleward edge, and draws polar panels with four curves:

    EPB FTA (dashed blue)       EPB corrected (solid blue)
    OCB FTA (dashed orange)     OCB corrected (solid orange)

plus the matched DMSP crossings (circles = SSUSI, triangles = SSJ5) that
anchored each correction. Only boundary lines are drawn; to see the
remapped auroral energy flux use plot_combined_aurora.py.

Panels shown: six evenly spaced overview times, plus every time with at
least one matched DMSP crossing, six panels per page. A panel title
reports "Corrected edges cross" if the corrected equatorward edge lies
poleward of the corrected poleward edge anywhere.

Expected inputs
---------------
For an event tag such as 20120112_1530_1930:

    <epb-root>/FTA_<tag>_EPB/corrected_boundaries.csv
    <epb-root>/FTA_<tag>_EPB/observation_matches.csv   (optional)
    <ocb-root>/FTA_<tag>_OCB/corrected_boundaries.csv
    <ocb-root>/FTA_<tag>_OCB/observation_matches.csv   (optional)

corrected_boundaries.csv needs: time, mlt, hemisphere, band, boundary
('equatorward' or 'poleward'), lat (original FTA |MLAT|) and lat_final
(corrected |MLAT|). The EPB and OCB files must share one hemisphere, one
band, and the same UTC x MLT grid.

observation_matches.csv needs: status ('matched' rows are used), boundary,
hemisphere, source ('SSUSI' or 'SSJ5'), matched_fta_time, mlt, lat.

Examples
--------
    # Events 4-6 from the table below, outputs under the current directory
    python plot_combined_boundaries.py

    # Any other event folders
    python plot_combined_boundaries.py --tag 20110820_1630_2100 --root runs/

Outputs: <output>/<event>_combined_epb_ocb_NN.png
Dependencies: numpy, pandas, matplotlib.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# Events analysed in the study. Each tag names the builder output folders
# FTA_<tag>_EPB and FTA_<tag>_OCB. Add rows here, or use --tag.
EVENTS = {
    4: "20120112_1530_1930",
    5: "20120112_2030_0030",
    6: "20120120_1530_1930",
}
EDGES = {                       # product: (boundary it corrects, colour)
    "EPB": ("equatorward", "tab:blue"),
    "OCB": ("poleward", "tab:orange"),
}
INSTRUMENTS = {"SSUSI": "o", "SSJ5": "^"}
KEYS = ["time", "mlt"]
PANELS_PER_PAGE = 6
OVERVIEW_PANELS = 6


def utc(values):
    """Parse a column of timestamps to UTC (tolerates mixed formats)."""
    return values.map(lambda value: pd.to_datetime(value, utc=True))


def selected_events(args):
    """Return (name, title, tag) for each requested event."""
    if args.tag:
        return [(tag, tag, tag) for tag in dict.fromkeys(args.tag)]
    return [(f"event_{n}_{EVENTS[n]}", f"Event {n}", EVENTS[n]) for n in dict.fromkeys(args.event)]


def read_edge(folder, product):
    """Read one product's corrected edge and its matched DMSP crossings.

    Returns (latitudes, markers, (hemisphere, band)) where ``latitudes`` has
    columns time, mlt, <product>_fta, <product>_corrected.
    """
    edge, _ = EDGES[product]
    path = folder / "corrected_boundaries.csv"
    data = pd.read_csv(path)
    data = data.loc[data.boundary == edge].copy()
    if data.empty:
        raise ValueError(f"{path} has no {edge} rows")
    for column in ("hemisphere", "band"):
        if data[column].isna().any() or data[column].nunique() != 1:
            raise ValueError(f"{path} must have a single {column}")
    hemisphere, band = data.iloc[0][["hemisphere", "band"]]
    data["time"] = utc(data.time)
    data["mlt"] = (pd.to_numeric(data.mlt) % 24).round(8) % 24     # stable join key
    values = data[["mlt", "lat", "lat_final"]].to_numpy(dtype=float)
    if data.time.isna().any() or not np.isfinite(values).all():
        raise ValueError(f"{path} has invalid times or coordinates")
    if not ((values[:, 1:] >= 0) & (values[:, 1:] <= 90)).all():
        raise ValueError(f"{path} must use latitude magnitudes from 0 to 90 degrees")

    markers = pd.DataFrame(columns=["time", "mlt", "lat", "source"])
    audit_path = folder / "observation_matches.csv"
    if audit_path.exists():
        try:
            audit = pd.read_csv(audit_path)
        except pd.errors.EmptyDataError:
            audit = pd.DataFrame()
        if not audit.empty and "matched_fta_time" in audit:
            matched = (audit.status.eq("matched") & audit.boundary.eq(edge)
                       & audit.hemisphere.eq(hemisphere) & audit.source.isin(INSTRUMENTS))
            markers = audit.loc[matched, ["matched_fta_time", "mlt", "lat", "source"]].rename(
                columns={"matched_fta_time": "time"})
            markers["time"] = utc(markers.time)
    else:
        print(f"Warning: {audit_path} is absent. {product} markers will be omitted.")

    latitudes = data[KEYS + ["lat", "lat_final"]].rename(
        columns={"lat": f"{product}_fta", "lat_final": f"{product}_corrected"})
    return latitudes, markers, (hemisphere, band)


def legend_handles(markers):
    """Line styles for all four curves, markers only for instruments present."""
    handles = [Line2D([], [], color=color, linestyle=style, label=f"{product} {edge} {label}")
               for product, (edge, color) in EDGES.items()
               for style, label in (("--", "FTA"), ("-", "corrected"))]
    for product, (_, color) in EDGES.items():
        for source, marker in INSTRUMENTS.items():
            if markers[product].source.eq(source).any():
                handles.append(Line2D([], [], linestyle="none", marker=marker, color=color,
                                      label=f"{product} {source} crossing"))
    return handles


def plot_event(name, title, tag, args):
    epb, epb_markers, epb_settings = read_edge(args.epb_root / f"FTA_{tag}_EPB", "EPB")
    ocb, ocb_markers, ocb_settings = read_edge(args.ocb_root / f"FTA_{tag}_OCB", "OCB")
    if epb_settings != ocb_settings:
        raise ValueError(f"EPB and OCB use different hemisphere or band settings: "
                         f"{epb_settings} versus {ocb_settings}")
    hemisphere, band = epb_settings
    grid = epb.merge(ocb, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if grid.empty or not grid["_merge"].eq("both").all():
        raise ValueError("EPB and OCB must share the same UTC and MLT grid")

    # Choose panels: evenly spaced overview times plus all observed times.
    markers = {"EPB": epb_markers, "OCB": ocb_markers}
    snapshots = dict(tuple(grid.sort_values("mlt").groupby("time")))
    times = list(snapshots)
    overview = {times[i] for i in np.linspace(0, len(times) - 1,
                                              min(OVERVIEW_PANELS, len(times)), dtype=int)}
    observed = set(epb_markers.time) | set(ocb_markers.time)
    chosen = sorted(overview | (observed & snapshots.keys()))

    # Common radial extent for every panel of this event.
    curves = [f"{p}_{k}" for p in EDGES for k in ("fta", "corrected")]
    lat_min = min([grid[curves].min().min()]
                  + [m.lat.abs().min() for m in markers.values() if not m.empty])
    radius_max = min(90, max(30, 95 - lat_min))
    crossing = grid.EPB_corrected > grid.OCB_corrected
    if crossing.any():
        print(f"Warning: {title} has {crossing.sum()} grid points where corrected EPB "
              "is poleward of corrected OCB. Affected panels are labelled.")

    for first in range(0, len(chosen), PANELS_PER_PAGE):
        page = chosen[first:first + PANELS_PER_PAGE]
        ncols = min(3, len(page))
        nrows = (len(page) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.8 * nrows + 1),
                                 subplot_kw={"projection": "polar"}, squeeze=False)
        for ax, timestamp in zip(axes.flat, page):
            frame = snapshots[timestamp]
            theta = np.r_[frame.mlt, frame.mlt.iloc[0] + 24] * np.pi / 12   # closed curve
            for product, (_, color) in EDGES.items():
                for kind, style in (("fta", "--"), ("corrected", "-")):
                    lat = frame[f"{product}_{kind}"]
                    ax.plot(theta, 90 - np.r_[lat, lat.iloc[0]], style, color=color, lw=1.8)
                points = markers[product].loc[markers[product].time.eq(timestamp)]
                for source, marker in INSTRUMENTS.items():
                    selected = points.loc[points.source.eq(source)]
                    ax.scatter(selected.mlt * np.pi / 12, 90 - selected.lat.abs(),
                               marker=marker, color=color, edgecolors="white", s=38, zorder=5)

            ax.set_theta_zero_location("S")
            ax.set_theta_direction(1)
            hours = np.arange(0, 24, 3)
            ax.set_xticks(hours * np.pi / 12, [f"{hour:02d}" for hour in hours])
            ticks = np.arange(10, radius_max + 0.01, 10)
            ax.set_yticks(ticks, [f"{90 - tick:.0f}°" for tick in ticks])
            ax.set_ylim(0, radius_max)
            panel_title = f"{timestamp:%Y-%m-%d %H:%M UTC}"
            if (frame.EPB_corrected > frame.OCB_corrected).any():
                panel_title += "\nCorrected edges cross"
            ax.set_title(panel_title, pad=14)

        for ax in list(axes.flat)[len(page):]:
            ax.set_visible(False)
        fig.suptitle(f"{title} | {band} | {hemisphere} hemisphere | Magnetic local time")
        fig.legend(handles=legend_handles(markers), loc="lower center",
                   ncol=min(4, ncols + 1), fontsize=9)
        fig.tight_layout(rect=(0.02, 0.16, 0.98, 0.92))
        path = args.output / f"{name}_combined_epb_ocb_{first // PANELS_PER_PAGE + 1:02d}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Parent of both FTA_<tag>_EPB and FTA_<tag>_OCB")
    parser.add_argument("--epb-root", type=Path, help="Parent of the EPB folders (overrides --root)")
    parser.add_argument("--ocb-root", type=Path, help="Parent of the OCB folders (overrides --root)")
    parser.add_argument("--output", type=Path,
                        help="Figure directory (default: <root>/combined_boundary_plots)")
    parser.add_argument("--event", type=int, nargs="+", choices=EVENTS, default=list(EVENTS),
                        help="Event numbers from the EVENTS table")
    parser.add_argument("--tag", nargs="+",
                        help="Event folder tags to plot instead of --event, e.g. 20120112_1530_1930")
    args = parser.parse_args()
    args.epb_root = args.epb_root or args.root
    args.ocb_root = args.ocb_root or args.root
    args.output = args.output or args.root / "combined_boundary_plots"
    args.output.mkdir(parents=True, exist_ok=True)

    failures = []
    for name, title, tag in selected_events(args):
        try:
            plot_event(name, title, tag, args)
        except (OSError, ValueError, KeyError) as error:
            failures.append(f"{title}: {error}")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
