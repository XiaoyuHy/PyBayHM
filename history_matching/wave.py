"""Wave management for multi-wave History Matching.

Functions
---------
fit_wave_emulators    : fit one GP emulator per output target
space_removal         : evaluate implausibility; return NROY points + impl matrix
iterative_space_removal : keep sampling until n_target NROY points are found
select_wave_points    : maximin selection of next-wave run points
"""

import time
import numpy as np
import pandas as pd

from GPemulator import GPEmulator, fit_GP
from .data_tools import scale_inputs, generate_lhs_design, maximin
from .implausibility import all_implausibilities, nroy_mask, cutoff_sweep, per_target_pass_rates


# ---------------------------------------------------------------------------
# Emulator fitting
# ---------------------------------------------------------------------------

def fit_wave_emulators(X_train: pd.DataFrame,
                        y_train: pd.DataFrame,
                        par_ranges: dict,
                        target_names: list,
                        degree: int = 1,
                        rbf: bool = False,
                        n_restarts: int = 15,
                        verbose: bool = True) -> dict:
    """Fit one GP emulator per output target.

    Inputs are automatically scaled to [0,1] before fitting.

    Parameters
    ----------
    X_train      : DataFrame (n, k)  physical parameter values
    y_train      : DataFrame (n, t)  simulator outputs (one column per target)
    par_ranges   : dict  {param_name: (lower, upper)}
    target_names : list of str  — which columns of y_train to emulate
    degree       : int   polynomial mean degree (default 1 = linear)
    rbf          : bool  True = isotropic RBF, False = ARD (default)
    n_restarts   : int   hyperparameter optimisation restarts
    verbose      : bool

    Returns
    -------
    dict  {target_name: fitted GPEmulator}
    """
    X_scaled = scale_inputs(X_train, par_ranges).values
    emulators = {}

    for name in target_names:
        y = y_train[name].values
        if verbose:
            print(f"  Fitting emulator for '{name}' ...", end=" ", flush=True)
        t0 = time.time()
        gp = GPEmulator(X_scaled, y, degree=degree, rbf=rbf)
        gp = fit_GP(gp, n_restarts=n_restarts)
        elapsed = time.time() - t0
        if verbose:
            status = "OK" if gp.theta is not None else "FAILED"
            print(f"{status}  ({elapsed:.1f}s)")
        emulators[name] = gp

    return emulators


# ---------------------------------------------------------------------------
# Space removal
# ---------------------------------------------------------------------------

def space_removal(emulators: dict,
                   candidates: pd.DataFrame,
                   par_ranges: dict,
                   targets: dict,
                   cutoff: float = 3.0,
                   verbose: bool = True):
    """Evaluate implausibility over candidates and return NROY points.

    Parameters
    ----------
    emulators  : dict  {target_name: fitted GPEmulator}
    candidates : DataFrame (n, k)  physical parameter values
    par_ranges : dict  {param_name: (lower, upper)}
    targets    : dict  {target_name: {'val': float, 'sigma': float}}
    cutoff     : float
    verbose    : bool

    Returns
    -------
    nroy_points : DataFrame — rows of candidates that are NROY
    impl_df     : DataFrame (n, n_targets) — implausibility scores for all candidates
    """
    X_scaled = scale_inputs(candidates, par_ranges).values
    impl_df  = all_implausibilities(emulators, X_scaled, targets)
    mask     = nroy_mask(impl_df, cutoff=cutoff)
    nroy_pts = candidates[mask].reset_index(drop=True)

    if verbose:
        n = len(candidates)
        n_nroy = int(mask.sum())
        print(f"  Space removal: {n_nroy} / {n} NROY  ({100*n_nroy/n:.2f}%)")
        per_target_pass_rates(impl_df, cutoff=cutoff)

    return nroy_pts, impl_df


def iterative_space_removal(emulators: dict,
                              par_ranges: dict,
                              targets: dict,
                              n_target: int = 1000,
                              batch_size: int = 20000,
                              cutoff: float = 3.0,
                              max_iter: int = 500,
                              param_names: list = None,
                              verbose: bool = True):
    """Iteratively sample until n_target NROY points are accumulated.

    Equivalent to the iterative LHS + filter loop in the R script.

    Parameters
    ----------
    emulators   : dict  {target_name: fitted GPEmulator}
    par_ranges  : dict  {param_name: (lower, upper)}
    targets     : dict  {target_name: {'val': float, 'sigma': float}}
    n_target    : int   desired number of NROY points
    batch_size  : int   LHS candidates per iteration
    cutoff      : float
    max_iter    : int   safety limit
    param_names : list of str — parameter order; defaults to sorted(par_ranges)
    verbose     : bool

    Returns
    -------
    DataFrame of shape (n_target, k) — sampled NROY points
    """
    if param_names is None:
        param_names = sorted(par_ranges.keys())

    all_nroy   = []
    total_cand = 0

    for iteration in range(1, max_iter + 1):
        candidates = generate_lhs_design(batch_size, par_ranges, param_names)
        nroy_pts, _ = space_removal(emulators, candidates, par_ranges, targets,
                                     cutoff=cutoff, verbose=False)
        all_nroy.append(nroy_pts)
        total_cand += batch_size
        accumulated = sum(len(d) for d in all_nroy)
        pass_rate   = len(nroy_pts) / batch_size

        if verbose:
            print(f"  Iter {iteration:3d}:  batch NROY = {len(nroy_pts):5d}  "
                  f"cumulative = {accumulated:5d} / {n_target}  "
                  f"({100*pass_rate:.2f}%)")

        if accumulated >= n_target:
            break

    result = pd.concat(all_nroy, ignore_index=True)

    if verbose:
        print(f"\n  Total candidates: {total_cand}  |  NROY found: {len(result)}")

    if len(result) > n_target:
        idx = np.random.choice(len(result), n_target, replace=False)
        result = result.iloc[idx].reset_index(drop=True)

    return result


# ---------------------------------------------------------------------------
# Next-wave design selection
# ---------------------------------------------------------------------------

def select_wave_points(nroy_points: pd.DataFrame,
                        n_runs: int,
                        par_ranges: dict,
                        n_baseline: int = 1000,
                        verbose: bool = True):
    """Select next-wave simulator run points via maximin, keeping a baseline.

    Equivalent to the double maximin call in the R script.

    Parameters
    ----------
    nroy_points : DataFrame (N, k)  all available NROY points
    n_runs      : int   number of points to select for running the simulator
    par_ranges  : dict  {param_name: (lower, upper)}
    n_baseline  : int   how many to retain as baseline for next wave (default 1000)
    verbose     : bool

    Returns
    -------
    run_points      : DataFrame (n_runs, k)  — points to send to simulator
    baseline_points : DataFrame (n_baseline, k)  — remaining NROY baseline
    """
    N = len(nroy_points)
    assert n_runs + n_baseline <= N, (
        f"Need {n_runs + n_baseline} points but only {N} NROY available. "
        "Run more iterations or reduce n_runs/n_baseline."
    )

    if verbose:
        print(f"  Selecting {n_runs} run points from {N} NROY (maximin)...")

    selected_idx = maximin(nroy_points, n_runs, par_ranges)
    run_points   = nroy_points.iloc[selected_idx].reset_index(drop=True)
    remaining    = nroy_points.drop(index=selected_idx).reset_index(drop=True)

    if verbose:
        print(f"  Selecting {n_baseline} baseline points from {len(remaining)} remaining (maximin)...")

    if len(remaining) > n_baseline:
        base_idx        = maximin(remaining, n_baseline, par_ranges)
        baseline_points = remaining.iloc[base_idx].reset_index(drop=True)
    else:
        baseline_points = remaining

    if verbose:
        print(f"  Run points: {len(run_points)}  |  Baseline: {len(baseline_points)}")

    return run_points, baseline_points
