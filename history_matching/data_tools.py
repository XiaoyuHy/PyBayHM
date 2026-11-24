"""Data tools for History Matching — Python equivalents of dataTools.R.

Functions
---------
convert_design_to_input   : map LHS [0,1] design → physical parameter space
scale_inputs              : map physical parameters → [0,1]
unscale_inputs            : map [0,1] → physical parameter space
generate_lhs_design       : Latin Hypercube Sample in physical parameter space
maximin                   : greedy maximin subset selection
"""

import numpy as np
import pandas as pd
from pyDOE2 import lhs          # pip install pyDOE2


# ---------------------------------------------------------------------------
# Scaling helpers
# ---------------------------------------------------------------------------

def convert_design_to_input(design: np.ndarray,
                             par_ranges: dict,
                             param_names: list) -> pd.DataFrame:
    """Map a [0,1]-scaled LHS design to physical parameter space.

    Equivalent to R's ``convertDesignToInput(..., scale="zero_one")``.

    Parameters
    ----------
    design : ndarray of shape (n, k)
        LHS design with values in [0, 1].
    par_ranges : dict  {param_name: (lower, upper)}
    param_names : list of str, length k
        Column order matching ``design``.

    Returns
    -------
    DataFrame of shape (n, k) with physical parameter values.
    """
    design = np.asarray(design, dtype=float)
    assert design.shape[1] == len(param_names), (
        f"design has {design.shape[1]} columns but {len(param_names)} param_names given"
    )
    out = {}
    for i, name in enumerate(param_names):
        lo, hi = par_ranges[name]
        out[name] = lo + design[:, i] * (hi - lo)
    return pd.DataFrame(out)


def scale_inputs(inputs: pd.DataFrame, par_ranges: dict) -> pd.DataFrame:
    """Scale physical parameter values to [0, 1].

    Parameters
    ----------
    inputs : DataFrame  columns are parameter names
    par_ranges : dict  {param_name: (lower, upper)}

    Returns
    -------
    DataFrame of same shape with values in [0, 1].
    """
    scaled = inputs.copy().astype(float)
    for col in scaled.columns:
        lo, hi = par_ranges[col]
        scaled[col] = (scaled[col] - lo) / (hi - lo)
    return scaled


def unscale_inputs(scaled: pd.DataFrame, par_ranges: dict) -> pd.DataFrame:
    """Reverse scale_inputs: [0,1] → physical parameter space.

    Parameters
    ----------
    scaled : DataFrame  columns are parameter names, values in [0, 1]
    par_ranges : dict  {param_name: (lower, upper)}

    Returns
    -------
    DataFrame of same shape with physical parameter values.
    """
    out = scaled.copy().astype(float)
    for col in out.columns:
        lo, hi = par_ranges[col]
        out[col] = lo + out[col] * (hi - lo)
    return out


def generate_lhs_design(n: int, par_ranges: dict,
                         param_names: list = None,
                         criterion: str = "maximin") -> pd.DataFrame:
    """Generate a Latin Hypercube Sample in physical parameter space.

    Parameters
    ----------
    n : int
        Number of sample points.
    par_ranges : dict  {param_name: (lower, upper)}
    param_names : list of str, optional
        Order of parameters; defaults to sorted(par_ranges.keys()).
    criterion : str
        Passed to pyDOE2.lhs (e.g. 'maximin', 'correlation', 'centermaximin').

    Returns
    -------
    DataFrame of shape (n, k) with physical parameter values.
    """
    if param_names is None:
        param_names = sorted(par_ranges.keys())
    k = len(param_names)
    design_01 = lhs(k, samples=n, criterion=criterion)
    return convert_design_to_input(design_01, par_ranges, param_names)


# ---------------------------------------------------------------------------
# Maximin subset selection (equivalent to hmer::maximin)
# ---------------------------------------------------------------------------

def maximin(points: pd.DataFrame, n_select: int,
            par_ranges: dict = None) -> np.ndarray:
    """Greedy maximin subset selection.

    Iteratively adds the point that maximises the minimum distance to all
    already-selected points, using normalised (or raw) coordinates.

    Equivalent to R's ``maximin()`` from hmer/dataTools.R.

    Parameters
    ----------
    points : DataFrame of shape (N, k)
    n_select : int
        Number of points to select (must be < N).
    par_ranges : dict, optional
        {param_name: (lower, upper)}.  When provided, coordinates are
        normalised to [0,1] before computing distances (recommended).

    Returns
    -------
    ndarray of int
        Row indices into ``points`` of the selected subset.
    """
    pts = points.values.astype(float)
    N, k = pts.shape

    assert 1 < n_select < N, f"n_select must be in (1, {N})"

    # Normalise to [0,1] for distance computation
    if par_ranges is not None:
        lo = np.array([par_ranges[c][0] for c in points.columns])
        hi = np.array([par_ranges[c][1] for c in points.columns])
        pts_norm = (pts - lo) / (hi - lo)
    else:
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        rng = np.where(hi - lo > 0, hi - lo, 1.0)
        pts_norm = (pts - lo) / rng

    selected = [np.random.randint(N)]
    remaining = list(range(N))
    remaining.remove(selected[0])

    # Maintain min-distance vector
    sel_pts = pts_norm[selected]
    min_dist = np.linalg.norm(pts_norm[remaining] - sel_pts[0], axis=1)

    while len(selected) < n_select:
        best_idx = int(np.argmax(min_dist))
        new_pt_idx = remaining[best_idx]
        selected.append(new_pt_idx)
        remaining.pop(best_idx)
        min_dist = np.delete(min_dist, best_idx)

        if remaining:
            new_dists = np.linalg.norm(
                pts_norm[remaining] - pts_norm[new_pt_idx], axis=1
            )
            min_dist = np.minimum(min_dist, new_dists)

    return np.array(selected)
