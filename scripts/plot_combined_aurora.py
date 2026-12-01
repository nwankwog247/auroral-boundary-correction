#!/usr/bin/env python3
"""Step 5b: Remap FTA energy flux with the joint EPB + OCB correction.

For each event and each selected UTC time, this script reruns FTA with the
same drivers used by the builder, moves the auroral flux grid so that its
equatorward edge follows the EPB correction and its poleward edge follows
the OCB correction, and saves a two-panel figure:

    left   original FTA flux, original edges (dashed)
    right  remapped flux, corrected edges (solid), and the peak shift of
           each edge in the title

Both panels show the matched DMSP crossings (black circles = SSUSI,
green triangles = SSJ5) when observation_matches.csv is present.

Geometric remapping
-------------------
At each MLT let E and P be the original equatorward and poleward |MLAT|,
and dE and dP their corrections (lat_final - lat), interpolated
periodically in MLT onto the FTA grid. A grid latitude L moves to L + s:

    E <= L <= P :  s = dE + (dP - dE) * (L - E) / (P - E)
    L <  E      :  s = dE * L / E               (tapers to 0 at 0° MLAT)
    L >  P      :  s = dP * (90 - L) / (90 - P) (tapers to 0 at 90°)

so the band edges move exactly by dE and dP and the flux values are
carried along unchanged. The remapping is rejected (ValueError) if the
original band has zero or negative width, the corrected edges cross or
touch, a latitude leaves [0, 90], or the grid folds (latitude order along
an MLT row changes). A time whose corrected edges cross on the boundary
grid is skipped with a message instead.

Expected inputs
---------------
For an event tag such as 20120112_1530_1930:

    <epb-root>/FTA_<tag>_EPB/corrected_boundaries.csv   (+ observation_matches.csv)
    <ocb-root>/FTA_<tag>_OCB/corrected_boundaries.csv   (+ observation_matches.csv)

corrected_boundaries.csv needs: time, mlt, hemisphere, boundary, lat,
lat_final, smu, sml, band. In the EPB file only equatorward rows may be
shifted; in the OCB file only poleward rows. Both files must contain both
edges with identical times, MLTs, original latitudes and drivers (smu, sml).
If present, cc_product must be EPB_circle / OCB_circle and
correction_boundary must be equatorward / poleward.

The FTA module must provide calc_fta_aual(AU, AL) returning 'mlats',
'mlts' and 'eflux', with MLT rows and latitude columns. Use the same FTA
module and coefficient directory as in Step 2.

Examples
--------
    python plot_combined_aurora.py --fta /path/fta_model_aual.py --inputs /path/inputs_aual
    python plot_combined_aurora.py --tag 20110820_1630_2100 --root runs/ --every 3 \\
        --fta /path/fta_model_aual.py --inputs /path/inputs_aual

Outputs: <output>/<event>/combined_aurora_<YYYYmmdd_HHMMSS>.png
Exit status is 1 if any event fails, saves nothing, or skips a time.
Dependencies: numpy, pandas, matplotlib.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Events analysed in the study (see plot_combined_boundaries.py).
EVENTS = {
    4: "20120112_1530_1930",
    5: "20120112_2030_0030",
    6: "20120120_1530_1930",
}
KEYS = ["time", "mlt", "boundary"]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def selected_events(args):
    """Return (name, title, tag) for each requested event."""
    if args.tag:
        return [(tag, tag, tag) for tag in dict.fromkeys(args.tag)]
    return [(f"event_{n}_{EVENTS[n]}", f"Event {n}", EVENTS[n]) for n in dict.fromkeys(args.event)]


def read_table(corrected, product, edge):
    """Read and validate one builder output; index by (time, mlt, boundary)."""
    df = pd.read_csv(corrected)
    required = {"time", "mlt", "hemisphere", "boundary", "lat", "lat_final", "smu", "sml", "band"}
    if not required.issubset(df):
        raise ValueError(f"{corrected}: missing columns {sorted(required - set(df))}")
    if df.empty:
        raise ValueError(f"{corrected}: no corrected boundary rows")
    if df.hemisphere.nunique() != 1 or df.band.nunique() != 1:
        raise ValueError(f"{corrected}: use one hemisphere and one band per run")
    for column in ("mlt", "lat", "lat_final", "smu", "sml"):
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column]).all():
            raise ValueError(f"{corrected}: nonfinite {column}")
    if not df.hemisphere.isin(["N", "S"]).all():
        raise ValueError(f"{corrected}: hemisphere must be N or S")
    if not df.boundary.isin(["equatorward", "poleward"]).all():
        raise ValueError(f"{corrected}: unknown boundary type")
    if not df.band.isin(["LBHL", "LBHS"]).all():
        raise ValueError(f"{corrected}: unknown emission band")
    if not df.mlt.between(0, 24, inclusive="left").all():
        raise ValueError(f"{corrected}: MLT must be in [0, 24)")
    if not (df.lat.between(0, 90).all() and df.lat_final.between(0, 90).all()):
        raise ValueError(f"{corrected}: lat and lat_final must be |MLAT| in [0, 90]")
    for column, expected in (("cc_product", f"{product}_circle"), ("correction_boundary", edge)):
        if column in df and not df[column].eq(expected).all():
            raise ValueError(f"{corrected}: expected {column}={expected}")
    df["time"] = df.time.map(lambda value: pd.to_datetime(value, utc=True))
    if df.time.isna().any() or df.duplicated(KEYS).any():
        raise ValueError(f"{corrected}: missing timestamp or duplicate boundary rows")
    if set(df.boundary) != {"equatorward", "poleward"}:
        raise ValueError(f"{corrected}: both original edges are required")
    other = df.loc[df.boundary.ne(edge)]
    if not np.allclose(other.lat, other.lat_final, atol=1e-9, rtol=0):
        raise ValueError(f"{corrected}: unexpected shifts outside the {edge} edge")
    return df.set_index(KEYS).sort_index()


def observed_crossings(path, hemisphere, edge):
    """Matched DMSP crossings for one edge, grouped by matched FTA time."""
    try:
        audit = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return {}
    if "matched_fta_time" not in audit:
        return {}
    matched = audit.loc[audit.status.eq("matched") & audit.boundary.eq(edge)
                        & audit.hemisphere.eq(hemisphere)].copy()
    matched["matched_fta_time"] = matched.matched_fta_time.map(
        lambda value: pd.to_datetime(value, utc=True))
    return {time: group for time, group in matched.groupby("matched_fta_time")}


def combine_corrections(epb, ocb):
    """Equatorward rows from the EPB run, poleward rows from the OCB run."""
    if not epb.index.equals(ocb.index):
        raise ValueError("EPB and OCB must have matching UTC, MLT, and boundary rows")
    for column in ("hemisphere", "band"):
        if not epb[column].equals(ocb[column]):
            raise ValueError(f"EPB and OCB {column} values disagree")
    if not np.allclose(epb[["lat", "smu", "sml"]], ocb[["lat", "smu", "sml"]], atol=1e-8, rtol=0):
        raise ValueError("EPB and OCB must share the original FTA edges and drivers")
    df = epb.copy()
    poleward = df.index.get_level_values("boundary") == "poleward"
    df.loc[poleward, "lat_final"] = ocb.loc[poleward, "lat_final"]
    return df


def run_fta(model, smu, sml):
    """Run FTA; return |MLAT|, MLT and energy flux arrays (MLT rows)."""
    result = model.calc_fta_aual(float(smu), float(sml))
    lat = np.abs(np.asarray(result["mlats"], dtype=float))
    mlt = np.asarray(result["mlts"], dtype=float)
    flux = np.asarray(result["eflux"], dtype=float)
    if lat.ndim != 2 or lat.shape != flux.shape:
        raise ValueError("Expected 2D latitude and energy flux arrays of equal shape")
    if mlt.ndim == 1 and len(mlt) == lat.shape[0]:
        mlt = np.broadcast_to(mlt[:, None], lat.shape)
    if mlt.shape != lat.shape:
        raise ValueError("Expected MLT rows and latitude columns; unsupported FTA grid")
    if not np.isfinite(lat).all() or not np.isfinite(mlt).all():
        raise ValueError("Invalid FTA coordinates")
    if np.any(np.ptp(mlt, axis=1) > 1e-6):
        raise ValueError("MLT must be constant along each FTA row")
    return lat, mlt, flux


# ---------------------------------------------------------------------------
# Remapping
# ---------------------------------------------------------------------------

def periodic(x, xp, fp):
    """Linear interpolation in MLT with wrap-around at 24 h."""
    xp = np.asarray(xp) % 24
    order = np.argsort(xp)
    xp, fp = xp[order], np.asarray(fp)[order]
    if len(np.unique(xp)) != len(xp):
        raise ValueError("Duplicate periodic MLT coordinates")
    return np.interp(np.asarray(x) % 24, np.r_[xp[-1] - 24, xp, xp[0] + 24],
                     np.r_[fp[-1], fp, fp[0]])


def deform(mlt, lat, table):
    """Return remapped latitudes for the FTA grid (see module docstring)."""
    edges = []
    for edge in ("equatorward", "poleward"):
        g = table[table.boundary == edge].sort_values("mlt")
        if len(g) < 2:
            raise ValueError(f"Need at least two MLT rows for {edge}")
        edges.append((periodic(mlt, g.mlt, g.lat), periodic(mlt, g.mlt, g.lat_final - g.lat)))
    (eq, deq), (pol, dpol) = edges
    if np.any(pol <= eq):
        raise ValueError("FTA band has zero or negative width")
    if np.any(eq + deq >= pol + dpol):
        raise ValueError("Corrected edges cross or collapse")

    fraction = np.clip((lat - eq) / (pol - eq), 0, 1)
    shift = deq + (dpol - deq) * fraction                                # inside the band
    shift = np.where(lat < eq, deq * lat / np.maximum(eq, 1e-9), shift)   # equatorward taper
    shift = np.where(lat > pol, dpol * (90 - lat) / np.maximum(90 - pol, 1e-9), shift)  # poleward taper
    newlat = lat + shift
    if np.any((newlat < 0) | (newlat > 90)):
        raise ValueError("Remapping leaves latitude range")
    before, after = np.diff(lat, axis=1), np.diff(newlat, axis=1)
    if np.any((np.abs(before) > 1e-9) & (before * after <= 0)):
        raise ValueError("Remapping folds latitude grid; inspect shifts")
    return newlat


def peak_shift_labels(g):
    """Title lines giving the largest |shift| of each edge and its MLT."""
    labels = []
    for product, edge in (("EPB", "equatorward"), ("OCB", "poleward")):
        boundary = g.loc[g.boundary.eq(edge)]
        shifts = boundary.lat_final - boundary.lat
        peak = shifts.abs().idxmax()
        shift = shifts.loc[peak]
        if abs(shift) < 1e-9:
            labels.append(f"{product} ({edge} edge) · 0°")
        else:
            direction = "poleward" if shift > 0 else "equatorward"
            labels.append(f"{product} ({edge} edge) · {shift:+.3g}° {direction} "
                          f"at {boundary.loc[peak, 'mlt']:.2f} MLT")
    return labels


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw(ax, mlt, lat, flux, levels):
    """Filled flux contours on a polar axis (00 MLT bottom, radius 90-|MLAT|)."""
    order = np.argsort(np.nanmedian(mlt, axis=1) % 24)
    mlt, lat, flux = mlt[order] % 24, lat[order], flux[order]
    keep = np.r_[True, np.diff(np.nanmedian(mlt, axis=1)) > 1e-8]   # drop duplicate MLT rows
    mlt, lat, flux = mlt[keep], lat[keep], flux[keep]
    th = np.concatenate([mlt, mlt[:1] + 24], axis=0) * np.pi / 12   # close the oval
    radius = 90 - np.concatenate([lat, lat[:1]], axis=0)
    z = np.concatenate([flux, flux[:1]], axis=0)
    im = ax.contourf(th, radius, z, levels=levels, cmap="inferno", extend="max")
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(1)
    ax.set_xticks(np.arange(0, 24, 3) * np.pi / 12)
    ax.set_xticklabels([f"{v:02}" for v in range(0, 24, 3)])
    ax.set_ylim(0, 40)
    ax.set_yticks([10, 20, 30, 40])
    ax.set_yticklabels(["80°", "70°", "60°", "50°"])
    for label in ax.get_yticklabels():
        label.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set_facecolor("white")
    ax.grid(alpha=0.3)
    return im


def overlay(ax, table, column, observed=None):
    """Edge curves (dashed if column == 'lat', solid otherwise) and DMSP markers."""
    original = column == "lat"
    for edge, color in (("equatorward", "cyan"), ("poleward", "lime")):
        rows = table[table.boundary.eq(edge)].sort_values("mlt")
        values = rows[column]
        ax.plot(np.r_[rows.mlt, rows.mlt.iloc[0] + 24] * np.pi / 12,
                90 - np.r_[values, values.iloc[0]],
                color=color, lw=1.6, linestyle="--" if original else "-",
                label=f"{edge.capitalize()} " + ("FTA" if original else "corrected"))
    if observed is not None:
        for source, marker, color in (("SSUSI", "o", "black"), ("SSJ5", "^", "tab:green")):
            points = observed[observed.source.eq(source)]
            if not points.empty:
                radius = 90 - points.lat.abs()
                ax.scatter((points.mlt % 24) * np.pi / 12, radius, marker=marker, color=color,
                           edgecolors="white", linewidths=0.8, s=44, zorder=6,
                           label=f"{source} observed")
                ax.set_ylim(0, min(90, max(ax.get_ylim()[1], radius.max() + 2)))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def plot_event(name, title, tag, args, model):
    epb_dir = args.epb_root / f"FTA_{tag}_EPB"
    ocb_dir = args.ocb_root / f"FTA_{tag}_OCB"
    epb = read_table(epb_dir / "corrected_boundaries.csv", "EPB", "equatorward")
    ocb = read_table(ocb_dir / "corrected_boundaries.csv", "OCB", "poleward")
    df = combine_corrections(epb, ocb)
    hemisphere, band = df.iloc[0][["hemisphere", "band"]]

    observed = []
    for directory, edge in ((epb_dir, "equatorward"), (ocb_dir, "poleward")):
        path = directory / "observation_matches.csv"
        if path.is_file():
            observed.append(observed_crossings(path, hemisphere, edge))
        else:
            print(f"Warning: {path} is missing. No {edge} DMSP markers.", file=sys.stderr)

    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    levels = np.linspace(0, args.vmax, 41)
    saved = skipped = 0
    for i, (time, g) in enumerate(df.reset_index().groupby("time", sort=True)):
        groups = [matches[time] for matches in observed if time in matches]
        if i % args.every and not groups:          # thin out times without observations
            continue
        if g.smu.nunique() != 1 or g.sml.nunique() != 1:
            raise ValueError(f"{time}: inconsistent drivers")
        edges = g.pivot(index="mlt", columns="boundary", values="lat_final")
        if edges.isna().any().any() or set(edges) != {"equatorward", "poleward"}:
            raise ValueError(f"{time}: both edges must cover the same MLT grid")
        if (edges.equatorward >= edges.poleward).any():
            print(f"Skipped {time}: joint correction crosses or collapses the edges", file=sys.stderr)
            skipped += 1
            continue

        lat, mlt, flux = run_fta(model, g.smu.iloc[0], g.sml.iloc[0])
        newlat = deform(mlt, lat, g)
        points = pd.concat(groups) if groups else None

        fig, axes = plt.subplots(1, 2, figsize=(13, 7), subplot_kw={"projection": "polar"},
                                 layout="constrained")
        original_ax, corrected_ax = axes
        draw(original_ax, mlt, lat, flux, levels)
        im = draw(corrected_ax, mlt, newlat, flux, levels)
        overlay(original_ax, g, "lat", points)
        overlay(corrected_ax, g, "lat_final", points)
        radius = min(90, max(original_ax.get_ylim()[1], corrected_ax.get_ylim()[1],
                             92 - g[["lat", "lat_final"]].min().min()))
        for ax in axes:
            ax.set_ylim(0, radius)
        original_ax.set_title("Original FTA", pad=18)
        corrected_ax.set_title("\n".join(["Combined EPB and OCB correction",
                                          "Peak shifts (Δ|MLAT|)", *peak_shift_labels(g)]), pad=18)
        original_ax.legend(loc="upper right", fontsize=8)
        fig.suptitle(f"{title} | {time:%Y-%m-%d %H:%M} UTC | {hemisphere} | {band}")
        fig.colorbar(im, ax=list(axes), shrink=0.72, label="FTA energy flux (original model units)")
        path = out / f"combined_aurora_{time:%Y%m%d_%H%M%S}.png"
        fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)
        print(f"Saved {path}")
        saved += 1
    print(f"{title}: {saved} figures saved, {skipped} snapshots skipped")
    return skipped == 0 and saved > 0


def load_model(fta_path, inputs):
    spec = importlib.util.spec_from_file_location("original_fta", Path(fta_path).resolve())
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    model.DataDir = str(Path(inputs).resolve()) + os.sep
    return model


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Parent of both FTA_<tag>_EPB and FTA_<tag>_OCB")
    parser.add_argument("--epb-root", type=Path, help="Parent of the EPB folders (overrides --root)")
    parser.add_argument("--ocb-root", type=Path, help="Parent of the OCB folders (overrides --root)")
    parser.add_argument("--event", type=int, nargs="+", choices=EVENTS, default=list(EVENTS),
                        help="Event numbers from the EVENTS table")
    parser.add_argument("--tag", nargs="+", help="Event folder tags to plot instead of --event")
    parser.add_argument("--fta", type=Path, required=True, help="Path to fta_model_aual.py")
    parser.add_argument("--inputs", type=Path, required=True, help="FTA coefficient directory")
    parser.add_argument("--output", type=Path, default=Path("FTA_combined_aurora_with_shifts"))
    parser.add_argument("--every", type=int, default=1,
                        help="Plot every Nth time, plus all times with matched crossings")
    parser.add_argument("--vmax", type=float, default=10, help="Energy flux colour maximum")
    args = parser.parse_args()
    if args.every < 1 or not np.isfinite(args.vmax) or args.vmax <= 0:
        parser.error("every and vmax must be positive")
    args.epb_root = args.epb_root or args.root
    args.ocb_root = args.ocb_root or args.root
    model = load_model(args.fta, args.inputs)

    failed = False
    for name, title, tag in selected_events(args):
        try:
            if not plot_event(name, title, tag, args, model):
                failed = True
        except (OSError, ValueError, KeyError) as error:
            print(f"{title}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
