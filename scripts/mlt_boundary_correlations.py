#!/usr/bin/env python3
"""Step 3: Cross-correlate historical boundary latitudes between MLT sectors.

This replaces the two earlier scripts MLT_R_circular_equatorward.py and
MLT_R_circular_poleward.py, which differed only in the boundary product.
Run it once per product:

    python mlt_boundary_correlations.py --product EPB_circle --input bls.pkl
    python mlt_boundary_correlations.py --product OCB_circle --input bls.pkl

What it computes
----------------
The input pickle holds a long record of fitted boundary latitudes, one row
per time and one column per MLT hour (at least 24 columns; only 0-23 are
used), together with the AU and AL indices at the same times. Rows are
grouped into activity bins of AU and |AL| (``AU_BIN_EDGES`` and
``AL_BIN_EDGES`` below; rows with AL > 0 are excluded). For every usable
bin and every pair of MLT hours (i, j), the Pearson correlation R between
the simultaneous boundary latitudes at i and at j is computed.

A bin is usable if it has at least ``--minimum-complete-rows`` rows in which
all 24 MLT hours are finite. The correlation itself only requires that the
two sectors of the pair are finite at the same time; a pair needs at least
``--minimum-points`` such times and must not be constant.

Circular display
----------------
Each 24 x 24 matrix is redrawn in polar form: the angle is the reference
MLT_i, the radius is the wrapped separation

    delta_MLT = ((MLT_j - MLT_i + 12) mod 24) - 12,  in [-12, +11]

and the colour is R. The dashed ring is delta_MLT = 0 (R = 1). Inner rings
are earlier MLT, outer rings later MLT. The radius is not latitude. 00 MLT
is at the bottom and 12 MLT at the top.

Outputs (in ``--output``)
-------------------------
<product>_all_MLT_pair_R_values.csv
    Long format: AU_bin, AL_bin, MLT_i, MLT_j, N, R. Both orderings of each
    off-diagonal pair and the diagonal are included. This is the file the
    correction builder (Step 4) reads.
AU_AL_coverage.csv
    Total and complete-oval rows for every activity bin.
R_matrix_AU_<bin>_AL_<bin>.csv, N_matrix_AU_<bin>_AL_<bin>.csv
    24 x 24 matrices; rows are target MLT_j, columns reference MLT_i.
R_circular_matrix_AU_<bin>_AL_<bin>.csv
    Rows delta_MLT = -12..+11, columns reference MLT_i.
R_circular_AU_<bin>_AL_<bin>.png
    The circular heat map.

Dependencies: numpy, pandas, scipy, matplotlib.
"""

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


# Activity bins (nT). Keep these identical to the bins the correction builder
# uses to look up R for an event, or the lookup will not find its bin.
AU_BIN_EDGES = np.array([0, 50, 100, 150, 200, 250, 300, 350, 400, 500, 700, 1000], dtype=float)
AL_BIN_EDGES = np.array([0, 100, 200, 300], dtype=float)          # |AL|
AU_LABELS = [f"{a:.0f}_{b:.0f}" for a, b in zip(AU_BIN_EDGES[:-1], AU_BIN_EDGES[1:])]
AL_LABELS = [f"{a:.0f}_{b:.0f}" for a, b in zip(AL_BIN_EDGES[:-1], AL_BIN_EDGES[1:])]

MLT_SECTORS = np.arange(24)
DELTA_VALUES = np.arange(-12, 12)
RADIAL_OFFSET = 13.0       # polar radius of delta_MLT = 0 (radii must be positive)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(path, product):
    """Load AU, AL, time and one boundary product from the pickle."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    if product not in data:
        raise KeyError(f"Missing {product!r} in {path}. Available keys: {list(data.keys())}")
    au = np.asarray(data["AU"], dtype=float).squeeze()
    al = np.asarray(data["AL"], dtype=float).squeeze()
    time = np.asarray(data["time"]).squeeze()
    boundary = np.array(data[product], dtype=float, copy=True)

    if boundary.ndim != 2:
        raise ValueError("Boundary array must be two dimensional (time, MLT).")
    nt, nmlt = boundary.shape
    if nmlt < 24:
        raise ValueError(f"Expected at least 24 MLT columns, found {nmlt}.")
    if not (len(au) == len(al) == len(time) == nt):
        raise ValueError("AU, AL, time and boundary time dimensions do not match.")

    au[~np.isfinite(au)] = np.nan
    al[~np.isfinite(al)] = np.nan
    boundary[~np.isfinite(boundary)] = np.nan
    print(f"Rows: {nt}; AU {np.nanmin(au):.0f} to {np.nanmax(au):.0f} nT; "
          f"AL {np.nanmin(al):.0f} to {np.nanmax(al):.0f} nT; "
          f"boundary {np.nanmin(boundary):.1f} to {np.nanmax(boundary):.1f} deg")
    return au, al, boundary


def activity_bins(au, al):
    """Return per-row AU and |AL| bin indices, -1 where outside the bins."""
    al_magnitude = np.where(al <= 0, -al, np.nan)           # keep AL <= 0 only
    au_index = np.digitize(au, AU_BIN_EDGES) - 1
    al_index = np.digitize(al_magnitude, AL_BIN_EDGES) - 1
    au_index[(au_index < 0) | (au_index >= len(AU_LABELS))] = -1
    al_index[(al_index < 0) | (al_index >= len(AL_LABELS))] = -1
    return au_index, al_index


def usable_bins(boundary, au_index, al_index, minimum_complete_rows):
    """Count rows per bin and return the bins with enough complete ovals."""
    complete = np.isfinite(boundary[:, :24]).sum(axis=1) == 24
    usable, coverage = [], []
    for a in range(len(AU_LABELS)):
        for b in range(len(AL_LABELS)):
            in_bin = (au_index == a) & (al_index == b)
            n_complete = int(np.sum(in_bin & complete))
            coverage.append({"AU_bin": AU_LABELS[a], "AL_bin": AL_LABELS[b],
                             "total_activity_rows": int(in_bin.sum()),
                             "complete_24MLT_rows": n_complete})
            print(f"AU={AU_LABELS[a]:>8s}, |AL|={AL_LABELS[b]:>8s}, complete rows={n_complete}")
            if n_complete >= minimum_complete_rows:
                usable.append((a, b, n_complete))
    return usable, pd.DataFrame(coverage)


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------

def pair_correlation(x_all, y_all, in_bin, minimum_points):
    """Pearson R of simultaneous finite values; NaN if too few or constant."""
    mask = in_bin & np.isfinite(x_all) & np.isfinite(y_all)
    x, y = x_all[mask], y_all[mask]
    n = len(x)
    if n < minimum_points or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan, n
    return pearsonr(x, y)[0], n


def build_r_matrix(boundary, in_bin, au_label, al_label, minimum_points):
    """Return the symmetric 24x24 R and N matrices and long-format rows."""
    r_matrix = np.full((24, 24), np.nan)
    n_matrix = np.zeros((24, 24), dtype=int)
    rows = []
    for i in MLT_SECTORS:
        for j in range(i, 24):
            r, n = pair_correlation(boundary[:, i], boundary[:, j], in_bin, minimum_points)
            r_matrix[j, i] = r_matrix[i, j] = r          # row = MLT_j, column = MLT_i
            n_matrix[j, i] = n_matrix[i, j] = n
            for a, b in [(i, j)] + ([(j, i)] if i != j else []):   # both orderings
                rows.append({"AU_bin": au_label, "AL_bin": al_label,
                             "MLT_i": int(a), "MLT_j": int(b), "N": int(n), "R": r})
    return r_matrix, n_matrix, rows


def wrapped_delta_mlt(mlt_j, mlt_i):
    """MLT_j - MLT_i wrapped to [-12, +11] hours (e.g. 0 vs 23 gives -1)."""
    return int(((mlt_j - mlt_i + 12) % 24) - 12)


def remap_r_matrix(r_matrix):
    """R(MLT_j, MLT_i) -> R(delta_MLT, MLT_i), rows delta = -12..+11."""
    circular = np.full((len(DELTA_VALUES), 24), np.nan)
    for i in MLT_SECTORS:
        for k, delta in enumerate(DELTA_VALUES):
            circular[k, i] = r_matrix[(i + delta) % 24, i]
    return circular


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def plot_circular_r_matrix(circular, product, a, b, output_path):
    """Polar heat map: angle = reference MLT, radius = delta MLT, colour = R."""
    # One 15-degree wedge per MLT hour, centred on the hour.
    theta_edges = np.linspace(-np.pi / 24, 2 * np.pi - np.pi / 24, 25)
    radial_edges = np.arange(0.5, 25.5, 1.0)       # delta -12..+11 -> radius 1..24
    theta_grid, radius_grid = np.meshgrid(theta_edges, radial_edges)

    fig = plt.figure(figsize=(13, 13))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("S")               # 00 MLT at the bottom
    ax.set_theta_direction(1)                     # 06 MLT on the right
    image = ax.pcolormesh(theta_grid, radius_grid, circular, cmap="coolwarm",
                          vmin=-1, vmax=1, shading="flat")

    ring = np.linspace(0, 2 * np.pi, 721)
    ax.plot(ring, np.full_like(ring, RADIAL_OFFSET), color="black", linewidth=2.2, linestyle="--")
    ax.text(np.deg2rad(188), RADIAL_OFFSET + 0.35, r"$\Delta$MLT = 0 identity",
            fontsize=10, rotation=8, ha="center", va="bottom")

    ax.set_xticks(np.array([0, 6, 12, 18]) * np.pi / 12)
    ax.set_xticklabels(["00", "06", "12", "18"], fontsize=15)
    ax.set_xticks(MLT_SECTORS * np.pi / 12, minor=True)
    ax.grid(which="minor", axis="x", linewidth=0.30, alpha=0.30)
    label_deltas = np.array([-12, -9, -6, -3, 0, 3, 6, 9])
    ax.set_yticks(label_deltas + RADIAL_OFFSET)
    ax.set_yticklabels([f"{d:+d}" if d else "0" for d in label_deltas], fontsize=10)
    ax.set_rlabel_position(25)
    ax.set_ylim(0.5, 24.5)
    ax.grid(True, linewidth=0.5, alpha=0.35)

    fig.text(0.13, 0.085, r"Inner rings: earlier MLT ($\Delta$MLT < 0)", fontsize=11)
    fig.text(0.68, 0.085, r"Outer rings: later MLT ($\Delta$MLT > 0)", fontsize=11, ha="right")
    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.10)
    cbar.set_label("Pearson cross-correlation R", fontsize=13)
    cbar.ax.tick_params(labelsize=10)
    ax.set_title(f"{product}: Circular MLT Cross-Correlation R\n"
                 f"{AU_BIN_EDGES[a]:.0f} ≤ AU < {AU_BIN_EDGES[a + 1]:.0f} nT, "
                 f"{AL_BIN_EDGES[b]:.0f} ≤ |AL| < {AL_BIN_EDGES[b + 1]:.0f} nT",
                 fontsize=16, pad=28)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def matrix_frame(matrix):
    labels = [f"MLT_{i:02d}" for i in MLT_SECTORS]
    frame = pd.DataFrame(matrix, index=labels, columns=labels)
    frame.index.name = "MLT_j"
    return frame


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Boundary and index pickle")
    parser.add_argument("--product", required=True,
                        help="Boundary key in the pickle, e.g. EPB_circle or OCB_circle")
    parser.add_argument("--output", help="Output directory (default: MLT_R_circular_<product>)")
    parser.add_argument("--minimum-points", type=int, default=10,
                        help="Minimum simultaneous samples for one MLT pair")
    parser.add_argument("--minimum-complete-rows", type=int, default=50,
                        help="Minimum complete 24-MLT rows for an activity bin to be used")
    args = parser.parse_args()
    if args.minimum_points < 3 or args.minimum_complete_rows < 0:
        parser.error("minimum-points must be at least 3; minimum-complete-rows nonnegative")
    output = args.output or f"MLT_R_circular_{args.product.split('_')[0]}"
    os.makedirs(output, exist_ok=True)

    au, al, boundary = load_data(args.input, args.product)
    au_index, al_index = activity_bins(au, al)
    print("\nActivity bin coverage")
    usable, coverage = usable_bins(boundary, au_index, al_index, args.minimum_complete_rows)
    coverage.to_csv(os.path.join(output, "AU_AL_coverage.csv"), index=False)
    if not usable:
        raise SystemExit("No AU/|AL| bin meets the complete-row threshold. "
                         "Check AU_AL_coverage.csv before lowering --minimum-complete-rows.")
    print(f"Usable bins: {len(usable)}")

    all_rows = []
    for a, b, n_complete in usable:
        tag = f"AU_{AU_LABELS[a]}_AL_{AL_LABELS[b]}"
        in_bin = (au_index == a) & (al_index == b)
        r_matrix, n_matrix, rows = build_r_matrix(boundary, in_bin, AU_LABELS[a], AL_LABELS[b],
                                                  args.minimum_points)
        all_rows.extend(rows)

        diagonal = np.diag(r_matrix)[np.isfinite(np.diag(r_matrix))]
        print(f"\n{tag} (complete ovals: {n_complete}): symmetric="
              f"{np.allclose(r_matrix, r_matrix.T, equal_nan=True)}, max |R_ii - 1|="
              f"{np.max(np.abs(diagonal - 1)) if diagonal.size else np.nan:.2e}")

        circular = remap_r_matrix(r_matrix)
        matrix_frame(r_matrix).to_csv(os.path.join(output, f"R_matrix_{tag}.csv"))
        matrix_frame(n_matrix).to_csv(os.path.join(output, f"N_matrix_{tag}.csv"))
        circular_frame = pd.DataFrame(circular, index=[f"delta_{d:+03d}" for d in DELTA_VALUES],
                                      columns=[f"MLT_{i:02d}" for i in MLT_SECTORS])
        circular_frame.index.name = "delta_MLT"
        circular_frame.to_csv(os.path.join(output, f"R_circular_matrix_{tag}.csv"))
        figure = os.path.join(output, f"R_circular_{tag}.png")
        plot_circular_r_matrix(circular, args.product, a, b, figure)
        print(f"Saved {figure}")

    master = os.path.join(output, f"{args.product}_all_MLT_pair_R_values.csv")
    pd.DataFrame(all_rows).to_csv(master, index=False)
    print(f"\nMain pairwise R file: {master}")


if __name__ == "__main__":
    main()
