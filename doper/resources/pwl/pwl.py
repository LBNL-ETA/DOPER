# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

""""Distributed Optimal and Predictive Energy Resources
Piecewise-linear module.
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations


def build_A(x, knots):
    """Design matrix for a piecewise-linear model with the given knot positions."""
    cols = [np.ones_like(x), x]
    for k in knots:
        cols.append(np.maximum(x - k, 0))
    return np.column_stack(cols)

def compute_envelope(x, y, quantile=0.5, mask=None, bin_width=1):
    """Compute quantile per bin over active points.

    mask: boolean mask selecting rows to include; None means use all rows.
    bin_width: width of each bin in x units (default 1 for integer-step data).
    """
    if mask is None:
        mask = np.ones(len(x), dtype=bool)
    x_active = (x[mask] / bin_width).round(0).astype(int) * bin_width
    y_active = y[mask]
    envelope = y_active.groupby(x_active).quantile(quantile)
    return envelope.index.to_numpy(dtype=float), envelope.to_numpy()

def fit_pwl(bin_x, bin_y, n_knots, anchor=None, anchor_weight=20):
    """Grid-search the best piecewise-linear fit over the bin envelope.

    n_knots: int or list of ints. If a list, all values are searched and results
             are returned together sorted by SSE, so the best n_knots is selected
             automatically.
    anchor: optional (x, y) tuple to prepend as a high-weight fixed point.
    Returns a DataFrame of all candidate fits sorted by SSE, plus the best knots and coeffs.
    """
    knot_candidates = bin_x.copy()

    if anchor is not None:
        bin_x = np.concatenate([[anchor[0]], bin_x])
        bin_y = np.concatenate([[anchor[1]], bin_y])
        weights = np.concatenate([[anchor_weight], np.ones(len(bin_x) - 1)])
    else:
        weights = np.ones(len(bin_x))

    y_mean = np.average(bin_y, weights=weights)
    ss_tot = (weights * (bin_y - y_mean) ** 2).sum()

    n_knots_list = [n_knots] if isinstance(n_knots, int) else list(n_knots)

    t_start = time.perf_counter()
    results = []
    for n in n_knots_list:
        for knots in combinations(knot_candidates, n):
            t0 = time.perf_counter()
            A = build_A(bin_x, knots)
            Aw = A * weights[:, None]
            yw = bin_y * weights
            coeffs, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
            sse = (weights * (bin_y - A @ coeffs) ** 2).sum()
            r2 = 1 - sse / ss_tot
            duration = time.perf_counter() - t0
            results.append({'n_knots': n, 'knots': knots, 'sse': sse, 'r2': r2,
                            'coeffs': coeffs, 'duration': duration})

    total_duration = time.perf_counter() - t_start
    results = pd.DataFrame(results).sort_values('sse').reset_index(drop=True)
    best = results.iloc[0]
    return results, best['knots'], best['coeffs'], total_duration

def plot_pwl(x, y, bin_x, bin_y, knots, coeffs, x_label, y_label,
             zoom_xlim=None, zoom_band=0.5, y_clamp=None, savefig=None):
    """Plot raw scatter, bin envelope, and fitted PWL with knot markers.

    zoom_xlim: explicit (lo, hi) for the zoom panel; if None, auto-set from knots.
    zoom_band: fraction of the knot span added as padding on each side of the zoom.
    y_clamp: optional (lo, hi) to clamp y_fit (e.g. (None, 0) for discharge limits).
             None means no clamping.
    savefig: file path to save the figure; None means do not save.
    """
    x_fit = np.linspace(min(x.min(), bin_x[0]),
                        max(x.max(), bin_x[-1]),
                        500)
    y_fit = build_A(x_fit, knots) @ coeffs
    if y_clamp is not None:
        y_fit = np.clip(y_fit, y_clamp[0], y_clamp[1])

    knot_label = [f'{k:.3g}' for k in knots]

    if zoom_xlim is None:
        knot_span = max(knots) - min(knots)
        pad = knot_span * zoom_band
        zoom_xlim = (min(knots) - pad, max(knots) + pad)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, xlim, title in zip(axs,
                               [None, zoom_xlim],
                               ['Full View', f'Zoomed View ({zoom_xlim[0]:.3g} to {zoom_xlim[1]:.3g})']):
        ax.scatter(x, y, s=0.8, alpha=0.2, label='data')
        ax.scatter(bin_x, bin_y, s=20, color='orange', zorder=5, label='bin envelope')
        ax.plot(x_fit, y_fit, 'r-', lw=2, label=f'pwl knots={knot_label}')
        for k in knots:
            ax.axvline(k, color='r', lw=1, linestyle='--')
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title)
        if xlim:
            ax.set_xlim(*xlim)

    axs[0].legend()
    plt.tight_layout()
    if savefig is not None:
        fig.savefig(savefig, dpi=600)
    plt.show()

def _is_pwl_power(value):
    """Return True if value is a list/array (piecewise-linear table), False for scalar."""
    return isinstance(value, (list, np.ndarray))

def _parse_pwl_table(value, n_cols=3):
    """Parse a 2-D piecewise-linear table into a tuple of column arrays.

    The first column is treated as the independent variable and must be strictly
    increasing. Returns one numpy array per column.
    """
    arr = np.array(value, dtype=float)
    if arr.ndim == 1:
        raise ValueError(
            f"PWL table must be 2-D with {n_cols} columns, got a 1-D array"
        )
    if arr.shape[1] != n_cols:
        raise ValueError(
            f"PWL table must have {n_cols} columns, got {arr.shape[1]}"
        )
    if not np.all(np.diff(arr[:, 0]) > 0):
        raise ValueError("First column of PWL table must be strictly increasing")
    return tuple(arr[:, i] for i in range(n_cols))

def _is_concave(x, y, tol=1e-9):
    """Return True if the piecewise-linear curve through (x, y) is concave.

    Requires strictly increasing x. Duplicate or unsorted breakpoints return
    False so the caller can fall back to a more general formulation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = np.diff(x)
    if np.any(dx <= 0):
        return False
    slopes = np.diff(y) / dx
    scale = max(1.0, float(np.max(np.abs(slopes)))) if len(slopes) else 1.0
    return bool(np.all(np.diff(slopes) <= tol * scale))
