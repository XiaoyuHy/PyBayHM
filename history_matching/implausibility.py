"""Implausibility calculations for History Matching.

A point x is Not Ruled Out Yet (NROY) if its implausibility

    I(x) = |E[f(x)] - z| / sqrt(Var[f(x)] + sigma_obs^2)

is <= cutoff for ALL targets simultaneously.

Functions
---------
implausibility_scores   : I(x) for one target, over all candidate points
all_implausibilities    : matrix of I values for all targets
nroy_mask               : boolean mask — True where all I <= cutoff
cutoff_sweep            : print pass-rates over a range of cutoffs
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Core implausibility
# ---------------------------------------------------------------------------

def implausibility_scores(pred_mean: np.ndarray,
                           pred_var: np.ndarray,
                           obs_val: float,
                           obs_sigma: float) -> np.ndarray:
    """Compute implausibility I(x) for a single target.

    Parameters
    ----------
    pred_mean : ndarray (n,)   GP posterior mean at each candidate point
    pred_var  : ndarray (n,)   GP posterior variance at each candidate point
    obs_val   : float          observed target value
    obs_sigma : float          observation uncertainty (1 σ)

    Returns
    -------
    ndarray (n,)  implausibility scores
    """
    pred_mean = np.asarray(pred_mean, dtype=float)
    pred_var  = np.asarray(pred_var,  dtype=float)
    denom = np.sqrt(np.maximum(pred_var, 0.0) + obs_sigma ** 2)
    return np.abs(pred_mean - obs_val) / denom


def all_implausibilities(emulators: dict,
                          X_scaled: np.ndarray,
                          targets: dict) -> pd.DataFrame:
    """Compute implausibility for every target at every candidate point.

    Parameters
    ----------
    emulators : dict  {target_name: fitted GPEmulator}
    X_scaled  : ndarray (n, k)  candidate inputs scaled to [0,1]
    targets   : dict  {target_name: {'val': float, 'sigma': float}}

    Returns
    -------
    DataFrame (n, n_targets) of implausibility scores.
    """
    impl = {}
    for name, gp in emulators.items():
        mean, var = gp.predict(X_scaled)
        t = targets[name]
        impl[name] = implausibility_scores(mean, var, t['val'], t['sigma'])
    return pd.DataFrame(impl)


def nroy_mask(impl_df: pd.DataFrame, cutoff: float = 3.0) -> np.ndarray:
    """Return boolean mask: True where ALL implausibilities <= cutoff.

    Parameters
    ----------
    impl_df : DataFrame (n, n_targets)  from all_implausibilities()
    cutoff  : float, default 3.0

    Returns
    -------
    ndarray (n,) of bool
    """
    return (impl_df.values <= cutoff).all(axis=1)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def cutoff_sweep(impl_df: pd.DataFrame,
                 cutoffs=(3, 4, 5, 6, 7, 8, 10, 15, 20),
                 label: str = "") -> None:
    """Print NROY counts and proportions for a range of cutoff values.

    Parameters
    ----------
    impl_df : DataFrame (n, n_targets)
    cutoffs : iterable of numeric cutoff values
    label   : optional header string
    """
    n = len(impl_df)
    if label:
        print(f"\n=== Cutoff sweep: {label} ===")
    else:
        print("\n=== Cutoff sweep ===")
    print(f"{'cutoff':>8}  {'NROY':>7}  {'total':>7}  {'%':>7}")
    print("-" * 36)
    for c in cutoffs:
        mask = (impl_df.values <= c).all(axis=1)
        n_nroy = int(mask.sum())
        print(f"{c:>8.1f}  {n_nroy:>7d}  {n:>7d}  {100*n_nroy/n:>6.2f}%")


def per_target_pass_rates(impl_df: pd.DataFrame,
                           cutoff: float = 3.0) -> None:
    """Print pass rate per target at a given cutoff.

    Parameters
    ----------
    impl_df : DataFrame (n, n_targets)
    cutoff  : float, default 3.0
    """
    n = len(impl_df)
    print(f"\nPer-target pass rates (I <= {cutoff}):")
    for col in impl_df.columns:
        vals   = impl_df[col].values
        n_pass = int((vals <= cutoff).sum())
        print(f"  {col:<30s}  pass: {n_pass:5d} / {n:5d}  "
              f"({100*n_pass/n:.1f}%)  min_I={vals.min():.3f}")


def inflate_target_sigma(targets: dict, target_name: str,
                          factor: float) -> dict:
    """Return a copy of targets with one target's sigma multiplied by factor.

    Parameters
    ----------
    targets     : dict  {name: {'val': float, 'sigma': float}}
    target_name : str   which target to inflate
    factor      : float multiplicative factor (e.g. 15.0)

    Returns
    -------
    dict — new targets dict with inflated sigma (original unchanged).
    """
    import copy
    t = copy.deepcopy(targets)
    old = t[target_name]['sigma']
    t[target_name]['sigma'] = old * factor
    print(f"Inflated {target_name}: sigma {old:.4f} → {t[target_name]['sigma']:.4f}  (×{factor})")
    return t
