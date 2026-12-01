#!/usr/bin/env python3
"""Step 1: Extract auroral boundary crossings from DMSP SSUSI and SSJ5 data.

For one UTC interval, this script reads DMSP SSUSI auroral EDR images
(NetCDF) and SSJ5 particle data (HDF5), finds the equatorward and poleward
edges of the auroral precipitation, and writes them to CSV. It also draws
up to N polar panels in which an SSJ5 pass is overlaid on the SSUSI image
closest to it in time.

How the boundaries are found
----------------------------
SSUSI (an imager)
    Pixels are grouped into MLT sectors (``MLT_STEP`` hours wide). In each
    sector the median energy flux is computed in latitude bins
    (``LAT_STEP`` degrees). Contiguous runs of bins whose median flux is at
    least ``THRESHOLD`` are found, and the run with the largest summed flux
    is kept. Its first and last bin centres are the equatorward and poleward
    edges. The boundary time is the median acquisition time of the
    above-threshold pixels in that edge bin, not the image mid time.

SSJ5 (an in situ particle detector)
    Each high-latitude pass is located from a peak in |MLAT|. On each side
    of the peak (before and after), the first and last samples whose
    converted electron energy flux is at least ``THRESHOLD`` are the
    candidate edges; the lower-|MLAT| one is equatorward and the higher one
    is poleward. Unlike SSUSI, the precipitation between the two edges is
    not required to be contiguous, so inspect passes with data gaps or
    several precipitation regions.

Outputs (in ``--out``)
----------------------
all_event_boundary_crossings.csv
    Every SSUSI and SSJ5 boundary inside the interval. Columns:
    source, file, orbit, hemisphere, pair_id, edge, time, mlat, mlt,
    n_pixels, peak_flux. ``mlat`` is signed (negative in the south).
    This is the file consumed by the correction builder (Step 4).
SSUSI_boundaries.csv, SSJ5_boundaries.csv
    The same rows split by instrument.
matched_panels.csv
    The SSJ5 passes that were paired with an SSUSI image for plotting.
DMSP_SSUSI_SSJ5_summary.png
    Polar overlay panels (00 MLT at the bottom, 12 MLT at the top).

Example
-------
    python extract_dmsp_boundaries.py \\
        --start "2012-01-12 15:30" --end "2012-01-12 19:30" \\
        --ssusi-root /data/ssusi/f18/apl/edr-aur \\
        --ssj5-glob "/data/ssj5/dms_20120112*_18e*.hdf5" \\
        --out DMSP_20120112_1530_1930

Dependencies: numpy, pandas, scipy, matplotlib, netCDF4 (SSUSI), h5py (SSJ5).
"""

import argparse
import glob
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


# ---------------------------------------------------------------------------
# Detection settings. These reproduce the values used in the original
# analysis. Change them only deliberately, and record the values you used.
# ---------------------------------------------------------------------------
THRESHOLD = 1.0          # Energy flux threshold, applied to SSUSI file units
                         # and to the converted SSJ5 flux (erg cm^-2 s^-1).
MIN_LAT = 45.0           # Ignore |MLAT| below this (degrees).
MLT_STEP = 0.5           # SSUSI MLT sector width (hours).
LAT_STEP = 0.25          # SSUSI latitude bin width (degrees).
MIN_SECTOR_PIXELS = 5    # Minimum valid SSUSI pixels in one MLT sector.
MIN_GROUP_BINS = 2       # Minimum consecutive above-threshold latitude bins.

SSJ5_PEAK_MIN_LAT = 70.0     # A pass peak must reach this |MLAT| (degrees).
SSJ5_PEAK_DISTANCE = 600     # Minimum samples between pass peaks.
SSJ5_SEARCH_SAMPLES = 600    # Samples searched on each side of a peak.
# SSJ5 'el_i_ener' is converted with eV -> erg (1.6002e-12) times 4*pi sr,
# as in the original analysis. Check this factor against your own
# convention for precipitating flux before comparing with other work.
SSJ5_FLUX_FACTOR = 1.6002e-12 * 4 * np.pi


@dataclass(frozen=True)
class Window:
    """Inclusive UTC interval of the event."""

    start: pd.Timestamp
    end: pd.Timestamp

    def contains(self, value):
        value = pd.Timestamp(value)
        return self.start <= value <= self.end

    def label(self):
        return f"{self.start:%Y-%m-%d %H:%M}–{self.end:%H:%M} UTC"


# ---------------------------------------------------------------------------
# SSUSI
# ---------------------------------------------------------------------------

def parse_ssusi_time(value):
    """Parse SSUSI 'YYYYDDDHHMMSS' metadata (DDD = day of year) to UTC."""
    value = str(value).strip()
    match = re.match(r"^(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", value)
    if not match:
        return pd.NaT
    year, doy, hour, minute, second = map(int, match.groups())
    return (pd.Timestamp(year, 1, 1, tz="UTC")
            + pd.Timedelta(days=doy - 1, hours=hour, minutes=minute, seconds=second))


def time_grid(ut, start, stop, fill):
    """Convert an SSUSI per-pixel UT map to datetime64 values.

    SSUSI files store UT as time of day, either in seconds or in hours,
    without a date. Both encodings are tried and the one that places most
    pixels between the pass start and stop times is kept. If the pass
    crosses 00 UTC, pixels after midnight are moved to the next day.
    """
    a = np.ma.filled(ut, np.nan).astype(float)
    a[a == fill] = np.nan
    good = a[np.isfinite(a)]
    if good.size == 0:
        return np.full(a.shape, np.datetime64("NaT"), dtype="datetime64[ns]")

    base = start.normalize()
    crosses_midnight = stop.normalize() > base
    candidates = []
    for scale in (1.0, 3600.0):                 # seconds, then hours
        if np.nanmin(good) < 0 or np.nanmax(good) * scale > 86400:
            continue
        ns = np.rint(a * scale * 1e9)
        dates = np.full(a.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
        mask = np.isfinite(ns)
        dates[mask] = base.to_datetime64() + ns[mask].astype("timedelta64[ns]")
        if crosses_midnight:
            early = mask & (dates < (start - pd.Timedelta(hours=1)).to_datetime64())
            dates[early] += np.timedelta64(1, "D")
        t = pd.to_datetime(dates[mask], utc=True)
        fraction = np.mean((t >= start - pd.Timedelta(minutes=2))
                           & (t <= stop + pd.Timedelta(minutes=2)))
        candidates.append((fraction, dates))

    if not candidates:
        raise ValueError("Unrecognized SSUSI UT encoding")
    candidates.sort(key=lambda item: item[0], reverse=True)
    if candidates[0][0] < 0.8:
        raise ValueError("SSUSI UT map does not agree with pass start/stop times")
    return candidates[0][1]


def read_ssusi_times(path):
    """Return the (start, stop) metadata times of one SSUSI file."""
    from netCDF4 import Dataset
    with Dataset(path) as nc:
        return (parse_ssusi_time(getattr(nc, "STARTING_TIME", "")),
                parse_ssusi_time(getattr(nc, "STOPPING_TIME", "")))


def read_ssusi(path):
    """Read one SSUSI auroral EDR file.

    Returns a dict with the file path, orbit number, pass start/stop times
    and, for each hemisphere present, the magnetic latitude, MLT, energy
    flux, per-pixel time, and a mask of valid pixels.
    """
    from netCDF4 import Dataset
    with Dataset(path) as nc:
        start = parse_ssusi_time(getattr(nc, "STARTING_TIME", ""))
        stop = parse_ssusi_time(getattr(nc, "STOPPING_TIME", ""))
        if pd.isna(start) or pd.isna(stop):
            raise ValueError("Missing or unrecognized SSUSI start/stop metadata")
        lat = np.ma.filled(nc.variables["LATITUDE_GEOMAGNETIC_GRID_MAP"][:], np.nan).astype(float)
        mlt = np.ma.filled(nc.variables["MLT_GRID_MAP"][:], np.nan).astype(float)
        fill = float(getattr(nc, "NO_DATA_IN_BIN_VALUE", -9999))
        hemis = {}
        for hemi, suffix in (("N", "NORTH"), ("S", "SOUTH")):
            energy_name, ut_name = f"ENERGY_FLUX_{suffix}_MAP", f"UT_{hemi}"
            if energy_name not in nc.variables or ut_name not in nc.variables:
                continue
            energy = np.ma.filled(nc.variables[energy_name][:], np.nan).astype(float)
            ut = nc.variables[ut_name][:]
            if energy.shape != lat.shape or energy.shape != mlt.shape or ut.shape != energy.shape:
                raise ValueError(f"{hemi} map dimensions differ")
            times = time_grid(ut, start, stop, fill)
            valid = (np.isfinite(lat) & np.isfinite(mlt) & np.isfinite(energy)
                     & (energy >= 0) & (energy != fill) & (mlt >= 0) & (mlt < 24)
                     & (np.abs(lat) >= MIN_LAT) & (np.abs(lat) <= 90) & ~np.isnat(times))
            valid &= (lat > 0) if hemi == "N" else (lat < 0)
            hemis[hemi] = dict(lat=lat, mlt=mlt, energy=energy, times=times, valid=valid)
    orbit = re.search(r"_SN\.(\d+)-", Path(path).name)
    return dict(path=str(path), orbit=orbit.group(1) if orbit else "unknown",
                start=start, stop=stop, hemis=hemis)


def circular_difference(x, center):
    """Signed MLT difference x - center wrapped to [-12, 12) hours."""
    return (x - center + 12) % 24 - 12


def extract_ssusi(data):
    """Return SSUSI boundary rows (see module docstring for the method)."""
    rows = []
    edges = np.arange(MIN_LAT, 90 + LAT_STEP, LAT_STEP)     # latitude bin edges
    for hemi, h in data["hemis"].items():
        valid = h["valid"]
        for center in np.arange(0, 24, MLT_STEP):
            sector = valid & (np.abs(circular_difference(h["mlt"], center)) < MLT_STEP / 2)
            if sector.sum() < MIN_SECTOR_PIXELS:
                continue
            lat = np.abs(h["lat"][sector])
            flux = h["energy"][sector]

            # Median flux in each latitude bin of this MLT sector.
            med = np.full(len(edges) - 1, np.nan)
            for j in range(len(med)):
                subset = (lat >= edges[j]) & (lat < edges[j + 1])
                if subset.any():
                    med[j] = np.nanmedian(flux[subset])

            # Contiguous above-threshold runs; keep the brightest.
            inds = np.flatnonzero(np.isfinite(med) & (med >= THRESHOLD))
            if inds.size == 0:
                continue
            groups = np.split(inds, np.where(np.diff(inds) > 1)[0] + 1)
            groups = [g for g in groups if len(g) >= MIN_GROUP_BINS]
            if not groups:
                continue
            group = max(groups, key=lambda g: np.nansum(med[g]))

            pair = f"{data['orbit']}_{hemi}_{center:04.1f}"
            for edge, idx in (("equatorward", group[0]), ("poleward", group[-1])):
                target = (edges[idx] + edges[idx + 1]) / 2       # bin centre
                pixels = (sector & (np.abs(h["lat"]) >= edges[idx])
                          & (np.abs(h["lat"]) < edges[idx + 1]) & (h["energy"] >= THRESHOLD))
                if not pixels.any():
                    continue
                ns = h["times"][pixels].astype("datetime64[ns]").astype("int64")
                observed = pd.Timestamp(int(np.median(ns)), unit="ns", tz="UTC")
                rows.append(dict(source="SSUSI", file=Path(data["path"]).name,
                                 orbit=data["orbit"], hemisphere=hemi, pair_id=pair,
                                 edge=edge, time=observed,
                                 mlat=target * (1 if hemi == "N" else -1),
                                 mlt=float(center), n_pixels=int(pixels.sum()),
                                 peak_flux=float(np.nanmax(h["energy"][pixels]))))
    return rows


def find_ssusi_files(root, window):
    """List SSUSI files for every day the window touches.

    ``root`` may be either a year directory containing day-of-year
    folders (``.../edr-aur/2012/012/*.NC``) or the parent of the year
    directories (``.../edr-aur/2012/012``).
    """
    root = Path(root)
    paths = set()
    for day in pd.date_range(window.start.normalize(), window.end.normalize(), freq="D"):
        doy = f"{day.dayofyear:03d}"
        for folder in (root / str(day.year) / doy, root / doy):
            for pattern in ("*.NC", "*.nc"):
                paths.update(glob.glob(str(folder / pattern)))
    return sorted(paths)


# ---------------------------------------------------------------------------
# SSJ5
# ---------------------------------------------------------------------------

def read_ssj5(path):
    """Read SSJ5 HDF5 (Madrigal layout) to a DataFrame with converted flux."""
    import h5py
    with h5py.File(path) as f:
        layout = f["Data"]["Array Layout"] if "Data" in f else f
        group = layout["1D Parameters"] if "1D Parameters" in layout else layout
        ts = np.asarray(layout["timestamps"][:]).ravel()
        df = pd.DataFrame({key: np.asarray(group[key][:]).ravel()
                           for key in ("mlat", "mlt", "el_i_ener")})
    if len(df) != len(ts):
        raise ValueError(f"SSJ5 dimensions inconsistent: {path}")
    df["time"] = pd.to_datetime(ts, unit="s", utc=True)
    df["flux"] = df["el_i_ener"] * SSJ5_FLUX_FACTOR
    return df.sort_values("time").reset_index(drop=True)


def extract_ssj5(df, path):
    """Return SSJ5 boundary rows and pass records (see module docstring).

    Each pass peak gives up to two crossing pairs: one on the side before
    the peak and one after it. Note that the peak spacing and search width
    are sample counts, so their duration depends on the data cadence.
    """
    lat = df.mlat.to_numpy()
    flux = df.flux.to_numpy()
    peaks, _ = find_peaks(np.nan_to_num(np.abs(lat)), height=SSJ5_PEAK_MIN_LAT,
                          distance=SSJ5_PEAK_DISTANCE)
    rows, passes = [], []
    for number, peak in enumerate(peaks, 1):
        hemi = "N" if lat[peak] > 0 else "S"
        sign = 1 if hemi == "N" else -1
        lo = max(0, peak - SSJ5_SEARCH_SAMPLES)
        hi = min(len(df), peak + SSJ5_SEARCH_SAMPLES + 1)
        for side, inds in (("before", np.arange(lo, peak)), ("after", np.arange(peak + 1, hi))):
            inds = inds[(lat[inds] * sign >= MIN_LAT) & np.isfinite(flux[inds])]
            above = inds[flux[inds] >= THRESHOLD]
            if len(above) < 2:
                continue
            endpoints = [int(above[0]), int(above[-1])]
            eq = min(endpoints, key=lambda i: abs(lat[i]))
            pol = max(endpoints, key=lambda i: abs(lat[i]))
            if eq == pol:
                continue
            pair = f"{Path(path).stem}_{number}_{hemi}_{side}"
            for edge, idx in (("equatorward", eq), ("poleward", pol)):
                rows.append(dict(source="SSJ5", file=Path(path).name, orbit=str(number),
                                 hemisphere=hemi, pair_id=pair, edge=edge,
                                 time=df.loc[idx, "time"], mlat=float(lat[idx]),
                                 mlt=float(df.loc[idx, "mlt"] % 24), n_pixels=1,
                                 peak_flux=float(flux[idx])))
            midpoint = df.loc[eq, "time"] + (df.loc[pol, "time"] - df.loc[eq, "time"]) / 2
            passes.append(dict(pair_id=pair, hemisphere=hemi, time=midpoint,
                               indices=inds, df=df, eq=eq, pol=pol))
    return rows, passes


# ---------------------------------------------------------------------------
# Matching and plotting
# ---------------------------------------------------------------------------

def theta(mlt):
    """MLT hours to polar angle in radians."""
    return np.asarray(mlt) * 2 * np.pi / 24


def format_polar_axis(ax):
    """00 MLT at the bottom, 12 MLT at the top; radius is 90 - |MLAT|."""
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(1)
    ax.set_xticks(np.arange(0, 2 * np.pi, np.pi / 4))
    ax.set_xticklabels(["00", "03", "06", "09", "12", "15", "18", "21"])
    ax.set_ylim(0, 45)
    ax.set_yticks([10, 20, 30, 40])
    ax.set_yticklabels(["80°", "70°", "60°", "50°"])
    ax.grid(alpha=0.3)


def ssusi_match(images, hemisphere, center, minutes, window):
    """Pick the SSUSI image whose pixels are closest in time to ``center``.

    Only pixels inside the event window and within ``minutes`` of the SSJ5
    pass are considered. Ties are broken by the larger pixel count.
    """
    best = None
    for s in images:
        if hemisphere not in s["hemis"]:
            continue
        h = s["hemis"][hemisphere]
        t = h["times"]
        mask = (h["valid"] & (t >= window.start.to_datetime64()) & (t <= window.end.to_datetime64())
                & (np.abs(t - center.to_datetime64()) <= np.timedelta64(minutes, "m")))
        if not np.any(mask):
            continue
        diffs = np.abs((t[mask] - center.to_datetime64()) / np.timedelta64(1, "s"))
        score = (float(np.nanmedian(diffs)), -int(mask.sum()))
        if best is None or score < best[0]:
            best = (score, s, mask)
    return None if best is None else (best[1], best[2])


def build_panel_data(p, images, ssusi_edges, match_minutes, window):
    """Collect everything one overlay panel needs, or None if no match."""
    hemisphere, center = p["hemisphere"], p["time"]
    chosen = ssusi_match(images, hemisphere, center, match_minutes, window)
    if chosen is None:
        return None
    s, mask = chosen

    df = p["df"].iloc[p["indices"]].copy()
    df = df.loc[(df.time >= window.start) & (df.time <= window.end)
                & df.mlat.notna() & df.mlt.notna() & df.flux.notna()
                & (df.mlat.abs() >= MIN_LAT)
                & ((df.mlat > 0) if hemisphere == "N" else (df.mlat < 0))]
    if df.empty:
        return None

    rows = [r for r in ssusi_edges
            if r["file"] == Path(s["path"]).name and r["hemisphere"] == hemisphere
            and window.contains(r["time"])
            and abs((pd.Timestamp(r["time"]) - center).total_seconds()) <= match_minutes * 60]

    eq_point, pol_point = p["df"].loc[p["eq"]], p["df"].loc[p["pol"]]
    if not (window.contains(eq_point["time"]) and window.contains(pol_point["time"])):
        return None

    return dict(pair_id=p["pair_id"], hemisphere=hemisphere, center=center,
                ssusi=s, ssusi_mask=mask, ssusi_hemi=s["hemis"][hemisphere],
                ssusi_rows=rows, ssj5_df=df, eq_point=eq_point, pol_point=pol_point)


def add_panel(ax, panel, ssusi_norm, ssj5_norm):
    """Draw SSUSI pixels, SSUSI edges, the SSJ5 track and SSJ5 crossings."""
    format_polar_axis(ax)
    ax.set_facecolor("#101725")

    h, mask = panel["ssusi_hemi"], panel["ssusi_mask"]
    ax.scatter(theta(h["mlt"][mask]), 90 - np.abs(h["lat"][mask]),
               c=h["energy"][mask], cmap="magma", norm=ssusi_norm,
               s=6, alpha=0.85, linewidths=0, rasterized=True, zorder=2)

    for edge, color, marker in (("equatorward", "deepskyblue", "o"), ("poleward", "white", "D")):
        chosen = [r for r in panel["ssusi_rows"] if r["edge"] == edge]
        if chosen:
            ax.scatter(theta([r["mlt"] for r in chosen]), [90 - abs(r["mlat"]) for r in chosen],
                       c=color, marker=marker, edgecolors="black", linewidths=0.4,
                       s=28, zorder=6)

    df = panel["ssj5_df"]
    values = df.flux.to_numpy(dtype=float)
    if np.any(np.isfinite(values) & (values > 0)):
        ax.scatter(theta(df.mlt.to_numpy() % 24), 90 - df.mlat.abs().to_numpy(),
                   c=np.maximum(values, ssj5_norm.vmin), cmap="viridis", norm=ssj5_norm,
                   s=14, marker=".", zorder=4, rasterized=True)
    else:
        ax.scatter(theta(df.mlt.to_numpy() % 24), 90 - df.mlat.abs().to_numpy(),
                   s=10, c="lime", zorder=4)

    eq, pol = panel["eq_point"], panel["pol_point"]
    ax.scatter(theta([eq.mlt % 24]), [90 - abs(eq.mlat)], marker="X", c="cyan",
               edgecolors="black", linewidths=0.8, s=110, zorder=9)
    ax.scatter(theta([pol.mlt % 24]), [90 - abs(pol.mlat)], marker="P", c="yellow",
               edgecolors="black", linewidths=0.8, s=110, zorder=9)
    ax.set_title(f"{panel['pair_id']}\n{panel['hemisphere']} | {panel['center']:%H:%M:%S} UTC",
                 fontsize=9, pad=10)


def choose_matched_panels(passes, images, ssusi_edges, match_minutes, max_panels, window):
    """Pair SSJ5 passes with SSUSI images in time order."""
    panels = []
    for p in sorted(passes, key=lambda x: x["time"]):
        panel = build_panel_data(p, images, ssusi_edges, match_minutes, window)
        if panel is None:
            print(f"NO MATCH for {p['pair_id']} at {p['time']}")
            continue
        panels.append(panel)
        print(f"MATCHED {p['pair_id']} with {Path(panel['ssusi']['path']).name}")
        if 0 < max_panels <= len(panels):
            break
    return panels


def plot_multipanel_figure(panels, out_path, window, ncols=3):
    """Save all matched panels in one figure with shared colour bars."""
    if not panels:
        return None
    n = len(panels)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)

    # Shared colour scales: linear for SSUSI, logarithmic for SSJ5.
    ssusi_values = np.concatenate([p["ssusi_hemi"]["energy"][p["ssusi_mask"]] for p in panels])
    ssusi_norm = Normalize(vmin=0, vmax=max(float(np.nanpercentile(ssusi_values, 98)), THRESHOLD * 2))
    ssj5_all = [v[np.isfinite(v) & (v > 0)]
                for v in (p["ssj5_df"].flux.to_numpy(dtype=float) for p in panels)]
    ssj5_all = [v for v in ssj5_all if v.size]
    if ssj5_all:
        values = np.concatenate(ssj5_all)
        vmin = max(float(np.nanpercentile(values, 5)), 1e-10)
        ssj5_norm = LogNorm(vmin=vmin, vmax=max(float(np.nanpercentile(values, 99)), vmin * 1.1))
    else:
        ssj5_norm = LogNorm(vmin=1e-10, vmax=1e-9)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.9 * ncols, 4.9 * nrows + 1.8),
                             subplot_kw={"projection": "polar"}, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, panel in zip(axes, panels):
        add_panel(ax, panel, ssusi_norm, ssj5_norm)
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.colorbar(ScalarMappable(norm=ssusi_norm, cmap="magma"), ax=axes[:n].tolist(),
                 location="left", shrink=0.82, pad=0.02).set_label(
        "SSUSI energy flux (file units)", fontsize=10)
    fig.colorbar(ScalarMappable(norm=ssj5_norm, cmap="viridis"), ax=axes[:n].tolist(),
                 location="right", shrink=0.82, pad=0.02).set_label(
        "SSJ5 electron energy flux (erg cm$^{-2}$ s$^{-1}$)", fontsize=10)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="deepskyblue",
               markeredgecolor="black", markersize=7, label="SSUSI equatorward edge"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=7, label="SSUSI poleward edge"),
        Line2D([0], [0], marker=".", color="forestgreen", linestyle="None", markersize=8,
               label="SSJ5 track / measured flux"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="cyan",
               markeredgecolor="black", markersize=9, label="SSJ5 equatorward crossing"),
        Line2D([0], [0], marker="P", color="none", markerfacecolor="yellow",
               markeredgecolor="black", markersize=9, label="SSJ5 poleward crossing"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01),
               frameon=False, fontsize=9)
    fig.suptitle(f"DMSP SSUSI and SSJ5 overlays\n{window.label()}", fontsize=14)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

COLUMNS = ["source", "file", "orbit", "hemisphere", "pair_id", "edge",
           "time", "mlat", "mlt", "n_pixels", "peak_flux"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, help='Event start, UTC, e.g. "2012-01-12 15:30"')
    parser.add_argument("--end", required=True, help='Event end, UTC, e.g. "2012-01-12 19:30"')
    parser.add_argument("--ssusi-root", required=True,
                        help="SSUSI EDR-AUR directory holding day-of-year folders, "
                             "or the parent of the year folders")
    parser.add_argument("--ssj5-glob", required=True, help="Quoted glob for SSJ5 HDF5 files")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--match-minutes", type=int, default=20,
                        help="Maximum SSUSI-SSJ5 time separation for a plotted panel")
    parser.add_argument("--max-panels", type=int, default=6,
                        help="Maximum overlay panels (0 = no limit)")
    parser.add_argument("--ncols", type=int, default=3, help="Panel columns in the figure")
    args = parser.parse_args()

    window = Window(pd.to_datetime(args.start, utc=True), pd.to_datetime(args.end, utc=True))
    if window.end <= window.start:
        parser.error("--end must be later than --start")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # SSUSI: keep only passes that overlap the window.
    images, ssusi_edges = [], []
    for path in find_ssusi_files(args.ssusi_root, window):
        try:
            start, stop = read_ssusi_times(path)
            if pd.isna(start) or pd.isna(stop) or stop < window.start or start > window.end:
                continue
            s = read_ssusi(path)
            rows = extract_ssusi(s)
            images.append(s)
            ssusi_edges.extend(rows)
            print(f"SSUSI: {Path(path).name}, boundary points: {len(rows)}")
        except Exception as exc:              # report and continue with other files
            print(f"WARNING SSUSI {Path(path).name}: {exc}")
    print(f"\nSSUSI image files intersecting event: {len(images)}")

    # SSJ5: keep crossing pairs whose two crossings both fall in the window.
    passes, ssj5_edges = [], []
    for path in sorted(glob.glob(args.ssj5_glob)):
        try:
            rows, candidates = extract_ssj5(read_ssj5(path), path)
            selected = [q for q in candidates
                        if window.contains(q["df"].loc[q["eq"], "time"])
                        and window.contains(q["df"].loc[q["pol"], "time"])]
            ids = {q["pair_id"] for q in selected}
            passes.extend(selected)
            ssj5_edges.extend(r for r in rows if r["pair_id"] in ids)
            print(f"SSJ5: {Path(path).name}, event pairs: {len(selected)}")
        except Exception as exc:
            print(f"WARNING SSJ5 {Path(path).name}: {exc}")
    print(f"\nSSJ5 crossing pairs fully in event: {len(passes)}")

    edges = pd.DataFrame([r for r in ssusi_edges + ssj5_edges if window.contains(r["time"])],
                         columns=COLUMNS)
    if edges.empty:
        print("No boundaries found in the interval; no CSV files written.")
    else:
        edges = edges.sort_values("time")
        edges.to_csv(out / "all_event_boundary_crossings.csv", index=False)
        edges[edges.source == "SSUSI"].to_csv(out / "SSUSI_boundaries.csv", index=False)
        edges[edges.source == "SSJ5"].to_csv(out / "SSJ5_boundaries.csv", index=False)

    panels = choose_matched_panels(passes, images, ssusi_edges, args.match_minutes,
                                   args.max_panels, window)
    pd.DataFrame([
        dict(ssj5_pair=p["pair_id"], hemisphere=p["hemisphere"], crossing_pair_time=p["center"],
             ssusi_file=Path(p["ssusi"]["path"]).name, ssusi_orbit=p["ssusi"]["orbit"],
             ssusi_pixels=int(p["ssusi_mask"].sum()))
        for p in panels
    ]).to_csv(out / "matched_panels.csv", index=False)

    saved = plot_multipanel_figure(panels, out / "DMSP_SSUSI_SSJ5_summary.png", window, args.ncols)
    print(f"\nCreated {len(panels)} matched overlay panels.")
    print(f"SAVED {saved}" if saved else "No matched panels; summary figure not created.")
    print(f"Output directory: {out.resolve()}")


if __name__ == "__main__":
    main()
