"""JULES History Matching — full Python workflow (replaces emuMOGP.R).

This script reproduces the R HM pipeline step by step:

  1.  Define parameter ranges and load wave data
  2.  Sensitivity analysis (GAM main effects)
  3.  Fit GP emulators (one per target)
  4.  LOO validation plots
  5.  Load observed targets
  6.  Space removal: evaluate implausibility, sigma inflation if needed
  7.  Iterative LHS + filter to accumulate NROY points
  8.  Maximin selection of next-wave run points
  9.  Save outputs

Usage
-----
    python jules_hm_example.py --wave_folder wave1 --output wave1

NOTE on NROY visualisation:
    The hmer R package's wave_points() gives a bespoke pairs plot of NROY vs
    ruled-out space.  To replicate it here you would need to call R from Python
    (via rpy2) or use a separate R script.  This script instead saves the NROY
    points and a parameter-density plot that you can pass to hmer separately.
"""

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from GPemulator import GPEmulator, fit_GP
from jules_emulation_example import (
    loo_predictions, plot_loo, plot_insample, _save_fig
)
from history_matching.data_tools import (
    scale_inputs, generate_lhs_design, maximin
)
from history_matching.implausibility import (
    all_implausibilities, nroy_mask, cutoff_sweep,
    per_target_pass_rates, inflate_target_sigma
)
from history_matching.wave import (
    fit_wave_emulators, space_removal,
    iterative_space_removal, select_wave_points
)
from history_matching.sensitivity import (
    main_effects, sensitivity_rankings, plot_main_effects,
    plot_main_effects_by_param
)


# ===========================================================================
# Configuration — edit these to match your experiment
# ===========================================================================

PARAM_NAMES = [
    "alpha_io", "fd_io", "nmass_io", "lma_io", "vint_io",
    "vsl_io", "g1_stomata_io", "dz0v_dh_io", "alpar_io", "q10_soil",
    "k_DPM", "k_RPM", "k_BIO", "k_HUM", "tlow_io", "tupp_io",
]

PAR_RANGES = {
    "alpha_io":      (0.04,    0.096),
    "fd_io":         (0.001,   0.06),
    "nmass_io":      (0.008,   0.03),
    "lma_io":        (0.05,    0.37),
    "vint_io":       (0,       46),
    "vsl_io":        (14,      40),
    "g1_stomata_io": (1.6,     6.0),
    "dz0v_dh_io":    (0.01,    0.15),
    "alpar_io":      (0.05,    0.15),
    "q10_soil":      (1.2,     3.0),
    "k_DPM":         (1.58e-7, 4.75e-7),
    "k_RPM":         (4.75e-9, 1.58e-8),
    "k_BIO":         (1.27e-8, 3.17e-8),
    "k_HUM":         (3.17e-10,1.58e-9),
    "tlow_io":       (0,       10),
    "tupp_io":       (30,      45),
}

TARGET_NAMES = ["gpp_smoothed_max", "nee_smoothed_min", "le_smoothed_max"]

# Physical justification: LE FLUXNET energy balance non-closure ~10-30%
LE_INFLATE_FACTOR = 15.0


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="JULES History Matching — Python workflow")
    p.add_argument("--wave_folder", type=str, default="wave1",
                   help="Folder containing wave CSV data.")
    p.add_argument("--data_csv",    type=str, default=None,
                   help="Wave ensemble CSV (defaults to <wave_folder>/IT_Col_comprehensive_metrics_...wave1.csv).")
    p.add_argument("--obs_csv",     type=str, default=None,
                   help="Observed targets CSV (defaults to <wave_folder>/IT-Col_obs_seasonal_metrics_...csv).")
    p.add_argument("--output",      type=str, default=None,
                   help="Output folder (defaults to <wave_folder>).")
    p.add_argument("--n_train",     type=int, default=200,
                   help="Number of training points (remaining used for test).")
    p.add_argument("--n_runs",      type=int, default=250,
                   help="Number of next-wave simulator run points to select.")
    p.add_argument("--n_nroy",      type=int, default=1000,
                   help="NROY points to accumulate for next-wave baseline.")
    p.add_argument("--cutoff",      type=float, default=3.0)
    p.add_argument("--n_restarts",  type=int,   default=15)
    p.add_argument("--degree",      type=int,   default=1,
                   help="GP mean degree (1=linear, 0=constant).")
    p.add_argument("--no_sensitivity", action="store_true",
                   help="Skip sensitivity analysis (faster).")
    return p.parse_args()


# ===========================================================================
# Helpers
# ===========================================================================

def load_wave_data(data_csv: str, n_train: int):
    """Load ensemble CSV, split training/test, return X, y DataFrames."""
    df = pd.read_csv(data_csv)
    inputs = df[PARAM_NAMES]
    outputs = df[TARGET_NAMES]
    X_train = inputs.iloc[:n_train].reset_index(drop=True)
    X_test  = inputs.iloc[n_train:].reset_index(drop=True)
    y_train = outputs.iloc[:n_train].reset_index(drop=True)
    y_test  = outputs.iloc[n_train:].reset_index(drop=True)
    print(f"  Training: {len(X_train)} points  |  Test: {len(X_test)} points")
    return X_train, X_test, y_train, y_test


def load_obs_targets(obs_csv: str) -> dict:
    """Load observed targets from CSV into {name: {'val':..., 'sigma':...}}."""
    obs = pd.read_csv(obs_csv)
    targets = {}
    for _, row in obs.iterrows():
        name = row['target']
        if name in TARGET_NAMES:
            targets[name] = {'val': float(row['obs_val']),
                             'sigma': float(row['obs_sigma'])}
    for name in TARGET_NAMES:
        if name not in targets:
            raise ValueError(f"Target '{name}' not found in {obs_csv}")
    return targets


def plot_wave_points(waves: dict,
                     param_names: list,
                     base_path: str,
                     p_size: float = 4.0,
                     alpha: float = 0.5):
    """Pairs plot of parameter points coloured by wave.

    Python equivalent of hmer::wave_points() — same layout and viridis-D
    reversed colour palette.

    Lower triangle : scatter of parameter pairs, one colour per wave
    Diagonal       : KDE density for each wave
    Upper triangle : blank (matches hmer behaviour)
    Colour palette : viridis-D reversed (matches hmer default)

    Parameters
    ----------
    waves       : dict  {label: DataFrame}
                  e.g. {"Wave 0 (all)": all_pts, "Wave 1 (NROY)": nroy_pts}
                  Keys become legend labels; order determines colour.
    param_names : list of str  — which columns to plot
    base_path   : str  output path without extension (.png and .pdf saved)
    p_size      : float  marker size (default 4)
    alpha       : float  marker alpha (default 0.5)
    """
    from matplotlib.lines import Line2D
    from scipy.stats import gaussian_kde
    import matplotlib.cm as cm

    k       = len(param_names)
    n_waves = len(waves)
    labels  = list(waves.keys())
    dfs     = list(waves.values())

    # Viridis-D reversed: evenly spaced colours
    cmap    = cm.get_cmap("viridis_r")
    colours = [cmap(i / max(n_waves - 1, 1)) for i in range(n_waves)]

    fig, axes = plt.subplots(k, k, figsize=(k * 2.2, k * 2.2))
    if k == 1:
        axes = np.array([[axes]])

    for row in range(k):
        for col in range(k):
            ax = axes[row, col]
            ax.tick_params(labelsize=6)

            if col > row:
                # Upper triangle — blank
                ax.set_visible(False)

            elif row == col:
                # Diagonal — KDE density per wave
                p = param_names[row]
                for i, df in enumerate(dfs):
                    v = df[p].dropna().values
                    if len(v) > 1:
                        try:
                            kde = gaussian_kde(v)
                            xs  = np.linspace(v.min(), v.max(), 200)
                            ax.plot(xs, kde(xs), color=colours[i], lw=1.5)
                            ax.fill_between(xs, kde(xs), alpha=0.15,
                                            color=colours[i])
                        except Exception:
                            pass
                ax.set_yticks([])

            else:
                # Lower triangle — scatter
                xp = param_names[col]
                yp = param_names[row]
                for i, df in enumerate(dfs):
                    ax.scatter(df[xp].values, df[yp].values,
                               s=p_size, color=colours[i],
                               alpha=alpha, linewidths=0, rasterized=True)

            # Axis labels on outer edges only
            if row == k - 1:
                ax.set_xlabel(param_names[col], fontsize=7)
            else:
                ax.set_xticklabels([])
            if col == 0 and row != col:
                ax.set_ylabel(param_names[row], fontsize=7)
            else:
                ax.set_yticklabels([])

    # Legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colours[i],
               markersize=6, label=labels[i])
        for i in range(n_waves)
    ]
    fig.legend(handles=legend_handles, loc="upper right",
               fontsize=8, frameon=True, title="Wave")

    fig.suptitle("Wave Points Location", fontsize=11, y=1.01)
    plt.tight_layout()
    _save_fig(fig, base_path)
    print(f"  Wave points plot saved: {base_path}.png / .pdf")



# ===========================================================================
# Main
# ===========================================================================

def main():
    args = parse_args()

    wave_folder = args.wave_folder
    out_folder  = args.output or wave_folder
    os.makedirs(out_folder, exist_ok=True)

    # Default file paths (match R script conventions)
    data_csv = args.data_csv or os.path.join(
        wave_folder,
        f"IT_Col_comprehensive_metrics_with_seasonal_demeaned_nee_{os.path.basename(wave_folder)}.csv"
    )
    obs_csv = args.obs_csv or os.path.join(
        wave_folder,
        "IT-Col_obs_seasonal_metrics_uncertainty_monthly_percentiles_demeaned_nee.csv"
    )

    print(f"\n{'='*70}")
    print(f"JULES History Matching — Wave: {wave_folder}")
    print(f"{'='*70}\n")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("=== Step 1: Load data ===")
    X_train, X_test, y_train, y_test = load_wave_data(data_csv, args.n_train)

    X_all = pd.concat([X_train, X_test], ignore_index=True)
    y_all = pd.concat([y_train, y_test], ignore_index=True)

    # Save inputs for wave tracking
    X_all.to_csv(os.path.join(out_folder, "inputs.csv"), index=False)

    # ------------------------------------------------------------------
    # 2. Sensitivity analysis
    # ------------------------------------------------------------------
    if not args.no_sensitivity:
        print("\n=== Step 2: Sensitivity analysis ===")
        try:
            eff = main_effects(X_all, y_all, TARGET_NAMES)
            ranks = sensitivity_rankings(eff)
            eff.to_csv(os.path.join(out_folder, "sensitivity_main_effects.csv"))
            ranks.to_csv(os.path.join(out_folder, "sensitivity_rankings.csv"), index=False)
            plot_main_effects(eff,
                              os.path.join(out_folder, "sensitivity_main_effects"))
            plot_main_effects_by_param(eff,
                              os.path.join(out_folder, "sensitivity_main_effects_by_param"))
            print("  Sensitivity saved.")
        except ImportError as e:
            print(f"  Skipped: {e}")
    else:
        print("\n=== Step 2: Sensitivity analysis — skipped ===")

    # ------------------------------------------------------------------
    # 3. Fit GP emulators
    # ------------------------------------------------------------------
    print("\n=== Step 3: Fit GP emulators ===")
    emulators = fit_wave_emulators(
        X_train, y_train, PAR_RANGES, TARGET_NAMES,
        degree=args.degree, rbf=False, n_restarts=args.n_restarts
    )

    # Save emulators
    emu_path = os.path.join(out_folder, "emulators.pkl")
    with open(emu_path, "wb") as f:
        pickle.dump(emulators, f)
    print(f"  Emulators saved: {emu_path}")

    # ------------------------------------------------------------------
    # 4. LOO validation plots
    # ------------------------------------------------------------------
    print("\n=== Step 4: LOO validation ===")
    X_train_scaled = scale_inputs(X_train, PAR_RANGES).values

    for t_name, gp in emulators.items():
        print(f"  {t_name}")
        mu_loo, var_loo = loo_predictions(gp)

        # LOO vs simulator scatter
        plot_insample(
            y_train[t_name].values, mu_loo, var_loo,
            os.path.join(out_folder, f"loo_insample_{t_name}")
        )
        # LOO per-parameter panels
        plot_loo(
            gp, X_train_scaled, y_train[t_name].values,
            PARAM_NAMES,
            os.path.join(out_folder, f"loo_params_{t_name}")
        )

    # ------------------------------------------------------------------
    # 5. Load observed targets
    # ------------------------------------------------------------------
    print("\n=== Step 5: Load observed targets ===")
    if obs_csv and os.path.exists(obs_csv):
        targets = load_obs_targets(obs_csv)
    else:
        # Fallback: use median ± 10% of ensemble range as dummy targets
        # so the script can run end-to-end for testing without an obs file.
        print(f"  WARNING: obs CSV not found ({obs_csv}).")
        print("  Using dummy targets: median ± 10% of ensemble range.")
        print("  Replace with real observations for a meaningful HM run.")
        targets = {}
        for name in TARGET_NAMES:
            vals  = y_all[name].values
            med   = float(np.median(vals))
            sigma = float((vals.max() - vals.min()) * 0.10)
            targets[name] = {'val': med, 'sigma': sigma}

    print(f"\n  {'Target':<30s} {'val':>10s}  {'sigma':>10s}  {'sigma%':>8s}")
    print("  " + "-" * 65)
    for name, t in targets.items():
        pct = abs(t['sigma'] / t['val']) * 100 if t['val'] != 0 else np.nan
        print(f"  {name:<30s} {t['val']:>10.4f}  {t['sigma']:>10.4f}  {pct:>7.1f}%")

    # Check obs vs ensemble range
    print(f"\n  {'Target':<30s} {'obs':>8s}  {'sim_min':>8s}  {'sim_max':>8s}  in_range?")
    print("  " + "-" * 68)
    for name in TARGET_NAMES:
        sim_min = y_all[name].min()
        sim_max = y_all[name].max()
        obs_v   = targets[name]['val']
        flag    = "YES" if sim_min <= obs_v <= sim_max else "NO ***"
        print(f"  {name:<30s} {obs_v:>8.4f}  {sim_min:>8.4f}  {sim_max:>8.4f}  {flag}")

    # ------------------------------------------------------------------
    # 6. Space removal — initial sweep + sigma inflation if needed
    # ------------------------------------------------------------------
    print("\n=== Step 6: Space removal ===")

    # Quick test on a small LHS sample
    test_candidates = generate_lhs_design(20000, PAR_RANGES, PARAM_NAMES)
    X_test_scaled   = scale_inputs(test_candidates, PAR_RANGES).values
    impl_test        = all_implausibilities(emulators, X_test_scaled, targets)

    cutoff_sweep(impl_test, label="all 3 targets, original sigma")
    per_target_pass_rates(impl_test, cutoff=args.cutoff)

    # Inflate LE sigma (physically motivated: energy balance non-closure)
    print(f"\n  Inflating le_smoothed_max sigma × {LE_INFLATE_FACTOR}")
    targets_inf = inflate_target_sigma(targets, "le_smoothed_max", LE_INFLATE_FACTOR)

    impl_inf = all_implausibilities(emulators, X_test_scaled, targets_inf)
    cutoff_sweep(impl_inf, label=f"le_smoothed_max sigma × {LE_INFLATE_FACTOR}")

    # ------------------------------------------------------------------
    # 7. Iterative NROY accumulation
    # ------------------------------------------------------------------
    print("\n=== Step 7: Iterative NROY accumulation ===")
    nroy_points = iterative_space_removal(
        emulators, PAR_RANGES, targets_inf,
        n_target=args.n_nroy,
        batch_size=20000,
        cutoff=args.cutoff,
        param_names=PARAM_NAMES
    )

    nroy_points.to_csv(os.path.join(out_folder, "nroy_points.csv"), index=False)
    print(f"\n  NROY points saved: {len(nroy_points)}")

    # Save per-target implausibility scores for the full test_candidates set
    # (used by diagnostics.py for James's individual-NROY analysis)
    impl_save = impl_inf.copy()
    impl_save.insert(0, "nroy_combined", nroy_mask(impl_inf, cutoff=args.cutoff))
    for t_name in TARGET_NAMES:
        impl_save[f"nroy_{t_name}"] = impl_inf[t_name] <= args.cutoff
    impl_save = pd.concat([test_candidates.reset_index(drop=True), impl_save], axis=1)
    impl_save.to_csv(os.path.join(out_folder, "implausibility_scores.csv"), index=False)
    print(f"  Implausibility scores saved: implausibility_scores.csv")

    # ------------------------------------------------------------------
    # 8. Select next-wave run points (maximin)
    # ------------------------------------------------------------------
    print(f"\n=== Step 8: Select {args.n_runs} wave run points (maximin) ===")
    run_points, baseline = select_wave_points(
        nroy_points, args.n_runs, PAR_RANGES, n_baseline=1000
    )

    next_wave = os.path.basename(wave_folder).replace(
        wave_folder[-1], str(int(wave_folder[-1]) + 1)
        if wave_folder[-1].isdigit() else "2"
    )
    run_csv = os.path.join(out_folder, f"inputsWave{next_wave[-1]}.csv")
    run_points.to_csv(run_csv, index=False)
    baseline.to_csv(os.path.join(out_folder, "baseline_samples.csv"), index=False)
    print(f"  Run points saved:   {run_csv}")
    print(f"  Baseline saved:     {out_folder}/baseline_samples.csv")

    # ------------------------------------------------------------------
    # 9. Diagnostic plots
    # ------------------------------------------------------------------
    print("\n=== Step 9: Diagnostic plots ===")

    # Implausibility distributions
    impl_all = all_implausibilities(
        emulators,
        scale_inputs(test_candidates, PAR_RANGES).values,
        targets_inf
    )
    mask_all = nroy_mask(impl_all, cutoff=args.cutoff)

    fig, axes = plt.subplots(1, len(TARGET_NAMES),
                              figsize=(5 * len(TARGET_NAMES), 4))
    for i, t_name in enumerate(TARGET_NAMES):
        ax = axes[i]
        ax.hist(impl_all[t_name].values, bins=50,
                color="steelblue", edgecolor="darkblue", alpha=0.8)
        ax.axvline(args.cutoff, color="red", lw=2, linestyle="--",
                   label=f"cutoff={args.cutoff}")
        pass_pct = 100 * (impl_all[t_name].values <= args.cutoff).mean()
        ax.set_title(f"{t_name}\npass: {pass_pct:.1f}%", fontsize=9)
        ax.set_xlabel("Implausibility")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    plt.tight_layout()
    _save_fig(fig, os.path.join(out_folder, "implausibility_distributions"))
    print("  Implausibility distributions saved.")


    # Wave points pairs plot — Python equivalent of hmer::wave_points()
    nroy_idx    = test_candidates.index[mask_all]
    nroy_subset = test_candidates.loc[nroy_idx].reset_index(drop=True)
    plot_wave_points(
        waves={"Wave 0 (all)": test_candidates, "Wave 1 (NROY)": nroy_subset},
        param_names=PARAM_NAMES,
        base_path=os.path.join(out_folder, "nroy_wave_points")
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("HISTORY MATCHING COMPLETE")
    print(f"{'='*70}")
    print(f"  NROY points:        {len(nroy_points)}")
    print(f"  Next-wave runs:     {len(run_points)}")
    print(f"  Baseline retained:  {len(baseline)}")
    print(f"  All outputs in:     {out_folder}/")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
