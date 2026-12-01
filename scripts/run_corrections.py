#!/usr/bin/env python3
"""Step 4: Run the FTA-DMSP correction builder for one edge over many events.

This replaces the two batch scripts
build_fta_dmsp_correction_epb_7_events_dmspmarker.py and
build_fta_dmsp_correction_ocb_7_events_dmspmarker.py, which differed only
in the edge they corrected. ``--edge`` now selects it:

    --edge equatorward   EPB_circle correlations -> FTA_<tag>_EPB/
    --edge poleward      OCB_circle correlations -> FTA_<tag>_OCB/

For every event the script finds the event's inputs, calls the builder
once, checks that corrected_boundaries.csv was written, and (unless
--no-plots) saves boundary_comparison*.png in the output folder. Each
figure shows the original (dashed) and corrected (solid) edges, plus the
DMSP crossings that matched an FTA time (circles = SSUSI, triangles = SSJ5).

Run Step 4 twice per event, once per edge, before Step 5.

Choosing events (pick one)
--------------------------
--event 4 5 6           numbered study events from events.py (default: all)
--start ... --end ...   one interval
--events-file FILE.csv  columns: start, end; optional: fta, dmsp, cc_pairs
                        (explicit input paths, relative to --root)

Finding inputs
--------------
Unless an events file gives explicit paths, inputs are found with path
patterns relative to --root. Patterns may use {tag}, {product} (EPB or
OCB), {start:...} and {end:...} (datetime format codes), and {end_tag}
(HHMM, or YYYYmmdd_HHMM when the event crosses midnight). Glob wildcards
are allowed, including ** for subfolders, but each pattern must match
exactly one file. The defaults follow the folder names used in the guide:

    --fta-pattern   FTA_TimeRuns_{tag}/FTA_time_dependent_boundaries.csv
    --dmsp-pattern  DMSP_{tag}/all_event_boundary_crossings.csv
    --cc-pattern    MLT_R_circular_{product}/{product}_circle_all_MLT_pair_R_values.csv

The layout used in the original analysis would be, for example:

    --dmsp-pattern "DMSP_7_Substorm_Events/DMSP_{start:%Y%m%d_%H%M}_{end_tag}_6panel/all_event_boundary_crossings.csv"

The builder
-----------
The correction itself is computed by a separate builder script (default:
build_fta_dmsp_correction.py for the equatorward edge and
build_fta_dmsp_correction_ocb.py for the poleward edge, next to this
script; override with --builder). It is called as

    builder --fta-boundaries F --dmsp-crossings D --cc-pairs C
            --cc-boundary EDGE --cc-hemisphere H --drivers X --cc-drivers X
            --band B --sources S --start T0 --end T1 --output DIR --no-plots

and must write DIR/corrected_boundaries.csv and DIR/observation_matches.csv
(see docs/WORKFLOW_GUIDE.md, Section 7, for the columns).

Examples
--------
    python run_corrections.py --edge equatorward --hemisphere N --dry-run
    python run_corrections.py --edge poleward --event 4 --hemisphere N
    python run_corrections.py --edge equatorward --start "2011-08-20 16:30" \\
        --end "2011-08-20 21:00" --hemisphere S

Exit status is 1 if any event fails.
"""

import argparse
import glob
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from events import EVENTS, event_tag


SCRIPT_DIR = Path(__file__).resolve().parent
EDGES = {   # edge: (product, default builder file name)
    "equatorward": ("EPB", "build_fta_dmsp_correction.py"),
    "poleward": ("OCB", "build_fta_dmsp_correction_ocb.py"),
}
DEFAULT_PATTERNS = {
    "fta": "FTA_TimeRuns_{tag}/FTA_time_dependent_boundaries.csv",
    "dmsp": "DMSP_{tag}/all_event_boundary_crossings.csv",
    "cc_pairs": "MLT_R_circular_{product}/{product}_circle_all_MLT_pair_R_values.csv",
}


# ---------------------------------------------------------------------------
# Events and inputs
# ---------------------------------------------------------------------------

def selected_events(args, parser):
    """Return a list of dicts with label, start, end, tag and explicit paths."""
    if args.start or args.end:
        if not (args.start and args.end):
            parser.error("--start and --end must be given together")
        rows = [dict(label="interval", start=args.start, end=args.end)]
    elif args.events_file:
        import pandas as pd
        table = pd.read_csv(args.events_file, dtype=str).fillna("")
        if not {"start", "end"} <= set(table.columns):
            parser.error(f"{args.events_file} needs 'start' and 'end' columns")
        rows = [dict(label=f"row {i + 1}", **row) for i, row in enumerate(table.to_dict("records"))]
    else:
        numbers = dict.fromkeys(args.event or EVENTS)
        rows = [dict(label=f"Event {n}", start=EVENTS[n][0], end=EVENTS[n][1]) for n in numbers]

    events = []
    for row in rows:
        start = datetime.fromisoformat(row["start"].strip())
        end = datetime.fromisoformat(row["end"].strip())
        if end <= start:
            parser.error(f"{row['label']}: end must be later than start")
        events.append(dict(row, start=start, end=end, tag=event_tag(start, end)))
    return events


def resolve(root, pattern, fields):
    """Expand one path pattern under root; it must match exactly one file."""
    text = str(root / pattern.format(**fields))
    matches = sorted(p for p in glob.glob(text, recursive=True) if Path(p).is_file())
    if not matches:
        raise ValueError(f"No file matches {text}")
    if len(matches) > 1:
        raise ValueError(f"Several files match {text}:\n  " + "\n  ".join(matches))
    return Path(matches[0]).resolve()


def builder_command(args, event):
    """Build the builder command line and the output folder for one event."""
    product = EDGES[args.edge][0]
    start, end = event["start"], event["end"]
    fields = dict(tag=event["tag"], product=product, start=start, end=end,
                  end_tag=end.strftime("%H%M" if start.date() == end.date() else "%Y%m%d_%H%M"))
    paths = {}
    for key, pattern in (("fta", args.fta_pattern), ("dmsp", args.dmsp_pattern),
                         ("cc_pairs", args.cc_pattern)):
        explicit = event.get(key, "")
        paths[key] = (resolve(args.root, explicit, fields) if explicit
                      else resolve(args.root, pattern, fields))
    output = args.output_root / f"FTA_{event['tag']}_{product}"

    command = [
        sys.executable, str(args.builder),
        "--fta-boundaries", str(paths["fta"]),
        "--dmsp-crossings", str(paths["dmsp"]),
        "--cc-pairs", str(paths["cc_pairs"]),
        "--cc-boundary", args.edge,
        "--cc-hemisphere", args.hemisphere,
        "--drivers", args.drivers,
        "--cc-drivers", args.drivers,
        "--band", args.band,
        "--sources", args.sources,
        "--start", start.isoformat(sep=" "),
        "--end", end.isoformat(sep=" "),
        "--output", str(output),
        "--no-plots",            # this script draws its own comparison figures
    ]
    return command, output


# ---------------------------------------------------------------------------
# Quick-look figure
# ---------------------------------------------------------------------------

def plot_boundary_comparison(output, args):
    """Original and corrected edges with matched DMSP crossings, 6 per page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd

    product = EDGES[args.edge][0]
    boundaries = pd.read_csv(output / "corrected_boundaries.csv")
    boundaries["time"] = boundaries["time"].map(lambda t: pd.to_datetime(t, utc=True))
    try:
        audit = pd.read_csv(output / "observation_matches.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        audit = pd.DataFrame()

    # Matched crossings of the corrected edge, keyed by matched FTA time.
    markers = {}
    if "matched_fta_time" in audit:
        matched = audit[(audit.status == "matched") & (audit.boundary == args.edge)
                        & (audit.hemisphere == args.hemisphere)].copy()
        matched["matched_fta_time"] = matched["matched_fta_time"].map(
            lambda t: pd.to_datetime(t, utc=True))
        markers = dict(tuple(matched.groupby("matched_fta_time")))

    # Six evenly spaced overview times plus every time with a matched crossing.
    times = sorted(boundaries.time.unique())
    overview = {times[i] for i in np.linspace(0, len(times) - 1, min(6, len(times)), dtype=int)}
    chosen = sorted(overview.union(markers))

    edges = (("equatorward", "tab:blue"), ("poleward", "tab:orange"))
    styles = (("lat", "--", "FTA"), ("lat_final", "-", "corrected"))
    sources = (("SSUSI", "o", "black"), ("SSJ5", "^", "tab:green"))
    handles = [Line2D([], [], color=color, linestyle=style, label=f"{edge} {label}")
               for edge, color in edges for _, style, label in styles]
    handles += [Line2D([], [], marker=marker, color=color, linestyle="none",
                       label=f"{source} observed") for source, marker, color in sources]
    min_lat = boundaries[["lat", "lat_final"]].min().min()
    if markers:
        min_lat = min(min_lat, min(group.lat.abs().min() for group in markers.values()))
    radius_max = min(90, max(50, 95 - min_lat))
    radial_ticks = np.arange(10, radius_max + 0.1, 10)

    for page, first in enumerate(range(0, len(chosen), 6), 1):
        snapshots = chosen[first:first + 6]
        ncols = min(3, len(snapshots))
        nrows = (len(snapshots) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5.4 * nrows + 0.8), squeeze=False,
                                 subplot_kw={"projection": "polar"}, facecolor="white")
        for ax, timestamp in zip(axes.flat, snapshots):
            sub = boundaries[boundaries.time == timestamp]
            for edge, color in edges:
                curve = sub[sub.boundary == edge].sort_values("mlt")
                if curve.empty:
                    continue
                theta = np.r_[curve.mlt, curve.mlt.iloc[0] + 24] * np.pi / 12   # closed curve
                for column, style, _ in styles:
                    lat = curve[column]
                    ax.plot(theta, 90 - np.r_[lat, lat.iloc[0]], style, color=color)
            observed = markers.get(timestamp)
            if observed is not None:
                for source, marker, color in sources:
                    points = observed[observed.source == source]
                    ax.scatter(points.mlt * np.pi / 12, 90 - points.lat.abs(), marker=marker, s=36,
                               color=color, edgecolors="white", linewidths=0.6, zorder=5)
            ax.set_theta_zero_location("S")          # 00 MLT at the bottom
            ax.set_theta_direction(1)
            ax.set_xticks(np.arange(0, 24, 3) * np.pi / 12)
            ax.set_xticklabels([f"{mlt:02d}" for mlt in range(0, 24, 3)])
            ax.set_ylim(0, radius_max)
            ax.set_yticks(radial_ticks)
            ax.set_yticklabels([f"{90 - tick:.0f}°" for tick in radial_ticks])
            count = 0 if observed is None else len(observed)
            ax.set_title(f"{timestamp:%Y-%m-%d %H:%M UT}\n{count} matched DMSP crossings", pad=14)
        for ax in list(axes.flat)[len(snapshots):]:
            ax.set_visible(False)
        fig.suptitle(f"{args.band}, {args.hemisphere} | {product}_circle {args.edge} correction")
        fig.legend(handles=handles, loc="lower center", ncol=min(3, ncols + 1), fontsize=8)
        fig.tight_layout(rect=(0, 0.12, 1, 0.94))
        name = "boundary_comparison.png" if page == 1 else f"boundary_comparison_{page:02d}.png"
        fig.savefig(output / name, dpi=180, facecolor="white")
        plt.close(fig)
        print(f"Saved {output / name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edge", required=True, choices=EDGES, help="Edge to correct")
    parser.add_argument("--hemisphere", choices=["N", "S"], default="N",
                        help="Hemisphere the correction is applied to (default: N); "
                             "use the matching correlation table")
    parser.add_argument("--band", choices=["LBHL", "LBHS"], default="LBHL", help="FTA band")
    parser.add_argument("--drivers", choices=["supermag", "aual"], default="supermag",
                        help="Index definition of the FTA run and of the correlation table "
                             "(they must match)")
    parser.add_argument("--sources", choices=["both", "SSUSI", "SSJ5"], default="both",
                        help="DMSP instruments used as anchors")

    events = parser.add_argument_group("events")
    events.add_argument("--event", type=int, nargs="+", choices=EVENTS,
                        help="Numbered study events from events.py (default: all)")
    events.add_argument("--start", help="Start of a single interval (UTC)")
    events.add_argument("--end", help="End of a single interval (UTC)")
    events.add_argument("--events-file", type=Path, help="CSV of intervals (see above)")

    paths = parser.add_argument_group("paths")
    paths.add_argument("--root", type=Path, default=Path.cwd(),
                       help="Directory the input patterns are relative to")
    paths.add_argument("--output-root", type=Path,
                       help="Parent of the FTA_<tag>_<product> output folders (default: --root)")
    paths.add_argument("--builder", type=Path, help="Correction builder script")
    paths.add_argument("--fta-pattern", default=DEFAULT_PATTERNS["fta"])
    paths.add_argument("--dmsp-pattern", default=DEFAULT_PATTERNS["dmsp"])
    paths.add_argument("--cc-pattern", default=DEFAULT_PATTERNS["cc_pairs"],
                       help="Correlation table; may be a single shared file")

    parser.add_argument("--no-plots", action="store_true", help="Skip boundary_comparison figures")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve inputs and print the commands without running them")
    args = parser.parse_args()

    if sum(bool(x) for x in (args.event, args.start or args.end, args.events_file)) > 1:
        parser.error("use only one of --event, --start/--end, --events-file")
    args.root = args.root.resolve()
    args.output_root = (args.output_root or args.root).resolve()
    args.builder = (args.builder or SCRIPT_DIR / EDGES[args.edge][1]).resolve()
    if not args.builder.is_file():
        parser.error(f"Builder not found: {args.builder} (pass --builder)")

    todo = selected_events(args, parser)
    completed, failures = 0, []
    for event in todo:
        print(f"\n{event['label']} | {event['start']:%Y-%m-%d %H:%M} to "
              f"{event['end']:%Y-%m-%d %H:%M} UTC | tag {event['tag']}", flush=True)
        try:
            command, output = builder_command(args, event)
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)
                if not (output / "corrected_boundaries.csv").is_file():
                    raise ValueError(f"Builder did not write {output / 'corrected_boundaries.csv'}")
                if not args.no_plots:
                    plot_boundary_comparison(output, args)
            completed += 1
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            failures.append(event["label"])
            print(f"{event['label']} failed: {error}", file=sys.stderr, flush=True)

    verb = "Inputs resolved" if args.dry_run else "Corrections completed"
    print(f"\n{verb}: {completed}/{len(todo)}")
    if failures:
        print(f"Failed: {', '.join(failures)}", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
