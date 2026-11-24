"""Quick single-output GP emulator test.

Fits one GP to gpp_smoothed_max from your wave CSV, runs LOO validation,
and saves diagnostic plots.

Usage
-----
    python test_single_output.py --data_csv wave1/IT_Col_comprehensive_metrics_with_seasonal_demeaned_nee_wave1.csv
"""

import argparse
import os
import numpy as np
import pandas as pd

from GPemulator import GPEmulator, fit_GP
from history_matching.data_tools import scale_inputs
from jules_emulation_example import loo_predictions, plot_insample, plot_loo

# ---------------------------------------------------------------------------
# Parameter config (edit to match your experiment)
# ---------------------------------------------------------------------------

PARAM_NAMES = [
    "alpha_io", "fd_io", "nmass_io", "lma_io", "vint_io",
    "vsl_io", "g1_stomata_io", "dz0v_dh_io", "alpar_io", "q10_soil",
    "k_DPM", "k_RPM", "k_BIO", "k_HUM", "tlow_io", "tupp_io",
]

PAR_RANGES = {
    "alpha_io":      (0.04,     0.096),
    "fd_io":         (0.001,    0.06),
    "nmass_io":      (0.008,    0.03),
    "lma_io":        (0.05,     0.37),
    "vint_io":       (0,        46),
    "vsl_io":        (14,       40),
    "g1_stomata_io": (1.6,      6.0),
    "dz0v_dh_io":    (0.01,     0.15),
    "alpar_io":      (0.05,     0.15),
    "q10_soil":      (1.2,      3.0),
    "k_DPM":         (1.58e-7,  4.75e-7),
    "k_RPM":         (4.75e-9,  1.58e-8),
    "k_BIO":         (1.27e-8,  3.17e-8),
    "k_HUM":         (3.17e-10, 1.58e-9),
    "tlow_io":       (0,        10),
    "tupp_io":       (30,       45),
}

TARGET = "gpp_smoothed_max"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_csv",   type=str, required=True,
                   help="Wave ensemble CSV file.")
    p.add_argument("--target",     type=str, default=TARGET,
                   help=f"Output column to emulate (default: {TARGET}).")
    p.add_argument("--n_train",    type=int, default=200,
                   help="Number of training rows (default: 200).")
    p.add_argument("--n_restarts", type=int, default=15)
    p.add_argument("--degree",     type=int, default=1,
                   help="GP mean degree: 0=const, 1=linear (default).")
    p.add_argument("--output",     type=str, default="test_output",
                   help="Output folder for plots.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print(f"Loading: {args.data_csv}")
    df = pd.read_csv(args.data_csv)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

    X_df    = df[PARAM_NAMES].iloc[:args.n_train].reset_index(drop=True)
    y_train = df[args.target].iloc[:args.n_train].values
    print(f"\n  Training points : {len(X_df)}")
    print(f"  Target          : {args.target}")
    print(f"  y range         : [{y_train.min():.4f}, {y_train.max():.4f}]")

    # ------------------------------------------------------------------
    # 2. Scale inputs to [0, 1]
    # ------------------------------------------------------------------
    X_scaled = scale_inputs(X_df, PAR_RANGES).values
    assert X_scaled.min() >= -1e-9 and X_scaled.max() <= 1 + 1e-9, \
        "Scaled inputs outside [0,1] — check PAR_RANGES vs data."
    print(f"\n  X scaled: [{X_scaled.min():.4f}, {X_scaled.max():.4f}]  ✓")

    # ------------------------------------------------------------------
    # 3. Fit GP
    # ------------------------------------------------------------------
    print(f"\nFitting GP (degree={args.degree}, ARD kernel, restarts={args.n_restarts}) ...")
    import time
    t0 = time.time()
    gp = GPEmulator(X_scaled, y_train, degree=args.degree, rbf=False)
    gp = fit_GP(gp, n_restarts=args.n_restarts)
    print(f"  Done in {time.time()-t0:.1f}s")

    if gp.theta is None:
        print("  ERROR: all restarts failed — no valid hyperparameters found.")
        return

    print(f"  Best theta (log-space): {np.round(gp.theta, 3)}")

    # ------------------------------------------------------------------
    # 4. LOO predictions
    # ------------------------------------------------------------------
    print("\nComputing LOO predictions ...")
    mu_loo, var_loo = loo_predictions(gp)

    residuals = y_train - mu_loo
    nrmse     = np.sqrt(np.mean(residuals**2)) / (y_train.max() - y_train.min())
    upper     = mu_loo + 2*np.sqrt(var_loo)
    lower     = mu_loo - 2*np.sqrt(var_loo)
    coverage  = np.mean((y_train >= lower) & (y_train <= upper))

    print(f"  NRMSE    : {nrmse:.4f}")
    print(f"  Coverage : {coverage:.3f}  (target ≈ 0.95)")

    # ------------------------------------------------------------------
    # 5. Plots
    # ------------------------------------------------------------------
    print("\nSaving plots ...")

    plot_insample(
        y_train, mu_loo, var_loo,
        os.path.join(args.output, f"loo_insample_{args.target}")
    )
    plot_loo(
        gp, X_scaled, y_train,
        PARAM_NAMES,
        os.path.join(args.output, f"loo_params_{args.target}")
    )

    print(f"  Saved to: {args.output}/")
    print("\nDone.")


if __name__ == "__main__":
    main()
