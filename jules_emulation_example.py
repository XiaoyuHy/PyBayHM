"""Example: fit a GP emulator to JULES ensemble data and evaluate it.

Usage
-----
    python jules_emulation_example.py [--rbf] [--degree 0] [--n_restarts 15]
                                      [--output ./output]
                                      [--wave_csv wave1/IT_Col_comprehensive_metrics_with_seasonal_demeaned_nee_wave1.csv]
                                      [--n_sample 30] [--target gpp_smoothed_max]
                                      [--seed 42]

The script:
  1. Loads n random samples from the wave 1 JULES ensemble CSV.
  2. Fits a GPEmulator with the specified settings.
  3. Evaluates in-sample predictive accuracy (NRMSE, log-score, coverage).
  4. Saves a diagnostic plot and a metrics CSV to the output folder.
  5. Saves the fitted emulator to a pickle file for later use in HM.

The saved emulator can be loaded and used for predictions on any new
input data (e.g. candidate NROY points) without re-fitting:

    import pickle
    import numpy as np
    with open('output/gp_emulator.pkl', 'rb') as f:
        gp = pickle.load(f)
    X_new = np.random.rand(1000, 5)   # 1000 candidate parameter sets
    mean, var = gp.predict(X_new)
"""

import argparse
import math
import os
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from GPemulator import GPEmulator, fit_GP
from history_matching.data_tools import scale_inputs


# ---------------------------------------------------------------------------
# Parameter and target configuration
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Fit a GP emulator to JULES wave 1 data.")
    p.add_argument("--wave_csv",   type=str,
                   default="wave1/IT_Col_comprehensive_metrics_with_seasonal_demeaned_nee_wave1.csv",
                   help="Wave 1 ensemble CSV.")
    p.add_argument("--n_sample",   type=int,  default=50,
                   help="Number of random rows to sample from the CSV (default 30).")
    p.add_argument("--target",     type=str,  default="gpp_smoothed_max",
                   help="Target output column to emulate.")
    p.add_argument("--seed",       type=int,  default=80,
                   help="Random seed for reproducible sampling.")
    p.add_argument("--output",     type=str,  default="wave1/emulator_example",
                   help="Output folder (created if it does not exist).")
    p.add_argument("--rbf",        type=lambda s: s.lower() == "true",
                   default=True,
                   help="True = isotropic RBF kernel; False = ARD kernel.")
    p.add_argument("--degree",     type=int,  default=0,
                   help="Polynomial mean degree: -1=none, 0=const, 1=linear, 2=quadratic.")
    p.add_argument("--n_restarts", type=int,  default=3,
                   help="Number of random restarts for hyperparameter optimisation.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, mean, var):
    """Return NRMSE, mean log-score, and +-2sigma coverage probability."""
    residuals = y_true - mean
    nrmse     = np.sqrt(np.mean(residuals ** 2)) / (y_true.max() - y_true.min())
    log_score = np.mean(-(residuals ** 2) / var - np.log(var))
    upper     = mean + 2.0 * np.sqrt(var)
    lower     = mean - 2.0 * np.sqrt(var)
    coverage  = np.mean((y_true >= lower) & (y_true <= upper))
    return nrmse, log_score, coverage


def loo_predictions(gp):
    """Leave-one-out GP predictions using the Cholesky-based shortcut.

    For each training point i, the LOO predictive mean and variance are:
        mu_loo_i  = y_i - (K^{-1} y)_i / (K^{-1})_{ii}
        var_loo_i = 1 / (K^{-1})_{ii}

    Parameters
    ----------
    gp : GPEmulator  (must be fitted)

    Returns
    -------
    mu_loo  : ndarray (n,)
    var_loo : ndarray (n,)
    """
    if gp.theta is None:
        raise RuntimeError("GP has not been fitted yet.")

    Kinv = gp.Kinv          # ChoInv of training covariance
    y    = gp.y_train

    Kinv_y    = Kinv.solve(y)                    # K^{-1} y
    Kinv_diag = np.array([                       # diag of K^{-1}
        Kinv.solve(np.eye(len(y))[:, i])[i]
        for i in range(len(y))
    ])
    Kinv_diag = np.maximum(Kinv_diag, 1e-12)

    var_loo = 1.0 / Kinv_diag
    mu_loo  = y - Kinv_y / Kinv_diag
    return mu_loo, var_loo


def _save_fig(fig, base_path):
    """Save a figure as both PNG and PDF (base_path should have no extension)."""
    fig.savefig(base_path + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(base_path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def _draw_interval_bars(ax, x_vals, lower, upper, lw=1.0, alpha=0.7, cap_ms=5):
    """Draw black +-2sigma bars with tick-mark caps at every point."""
    for j in range(len(x_vals)):
        ax.plot([x_vals[j], x_vals[j]], [lower[j], upper[j]],
                "-", color="black", alpha=alpha, lw=lw,
                solid_capstyle="butt", zorder=2)
        ax.plot(x_vals[j], upper[j], "_", color="black",
                alpha=alpha, lw=lw, ms=cap_ms, zorder=2)
        ax.plot(x_vals[j], lower[j], "_", color="black",
                alpha=alpha, lw=lw, ms=cap_ms, zorder=2)


def plot_loo(gp, X, y_true, param_names, base_path, ncols=4):
    """LOO diagnostic: one subplot per input parameter.

    x-axis : normalised parameter value (column of X, assumed already in [0,1])
    y-axis : LOO GP prediction +- 2sigma
    Bars   : black with tick-mark caps
    Green  : true value within +-2sigma LOO interval
    Red    : true value outside +-2sigma LOO interval

    Saves both <base_path>.png and <base_path>.pdf.
    """
    mu_loo, var_loo = loo_predictions(gp)
    upper  = mu_loo + 2.0 * np.sqrt(var_loo)
    lower  = mu_loo - 2.0 * np.sqrt(var_loo)
    within = (y_true >= lower) & (y_true <= upper)

    k     = X.shape[1]
    nrows = math.ceil(k / ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 3.5, nrows * 3.0),
                             sharex=False, sharey=False)
    axes = np.array(axes).ravel()

    for col in range(k):
        ax  = axes[col]
        x_i = X[:, col]

        _draw_interval_bars(ax, x_i, lower, upper)

        ax.scatter(x_i[within],  mu_loo[within],
                   c="green", s=20, zorder=3)
        ax.scatter(x_i[~within], mu_loo[~within],
                   c="red",   s=20, zorder=3)

        ax.set_xlabel(param_names[col], fontsize=8)
        ax.set_ylabel("GP LOO prediction", fontsize=7)
        ax.tick_params(labelsize=7)

    for idx in range(k, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Leave-one-out GP predictions (green = within +-2sigma, red = outside)",
                 fontsize=10, y=1.01)
    plt.tight_layout()
    _save_fig(fig, base_path)


def plot_insample(y_true, mean, var, base_path):
    """Scatter: simulator output vs LOO GP prediction with +-2sigma bars.

    Saves both <base_path>.png and <base_path>.pdf.
    """
    upper  = mean + 2.0 * np.sqrt(var)
    lower  = mean - 2.0 * np.sqrt(var)
    within = (y_true >= lower) & (y_true <= upper)

    fig, ax = plt.subplots(figsize=(8, 7))

    _draw_interval_bars(ax, y_true, lower, upper)

    ax.plot(y_true, y_true, "k-", lw=1.2, label="1:1 line", zorder=3)

    ax.scatter(y_true[within],  mean[within],
               c="green", s=25, zorder=4, label="Within +-2sigma")
    ax.scatter(y_true[~within], mean[~within],
               c="red",   s=25, zorder=4, label="Outside +-2sigma")

    ax.set_xlabel("Simulator output")
    ax.set_ylabel("GP LOO prediction")
    ax.set_title("Leave-one-out GP prediction vs simulator")
    ax.legend()
    plt.tight_layout()
    _save_fig(fig, base_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    os.makedirs(args.output, exist_ok=True)
    print(f"Output folder : {args.output}")
    print(f"Wave CSV      : {args.wave_csv}")
    print(f"Target        : {args.target}")
    print(f"Sample size   : {args.n_sample}  (seed={args.seed})")
    print(f"Kernel        : {'RBF (isotropic)' if args.rbf else 'ARD (per-dimension)'}")
    print(f"Mean degree   : {args.degree}")
    print(f"Restarts      : {args.n_restarts}")

    # ------------------------------------------------------------------
    # 1. Load wave 1 data and draw random sample
    # ------------------------------------------------------------------
    df = pd.read_csv(args.wave_csv)
    df_sample = df.sample(n=args.n_sample, random_state=args.seed).reset_index(drop=True)

    X_df = df_sample[PARAM_NAMES]
    y_raw = df_sample[args.target].values

    # Scale inputs to [0, 1] using PAR_RANGES
    X_scaled = scale_inputs(X_df, PAR_RANGES).values
    X = X_scaled
    y = y_raw

    print(f"\nData loaded: X {X.shape}, y {y.shape}")
    print(f"  y range: [{y.min():.4f}, {y.max():.4f}]")

    # ------------------------------------------------------------------
    # 2. Fit emulator
    # ------------------------------------------------------------------
    t0 = time.time()
    gp = GPEmulator(X, y, degree=args.degree, rbf=args.rbf)
    gp = fit_GP(gp, n_restarts=args.n_restarts)
    elapsed = time.time() - t0
    print(f"Fitting complete in {elapsed:.1f}s")

    if gp.theta is None:
        print("ERROR: fitting failed -- no valid hyperparameters found.")
        return

    print(f"Best theta (log-space): {gp.theta}")

    # ------------------------------------------------------------------
    # 3. LOO evaluation
    # ------------------------------------------------------------------
    mu_loo, var_loo = loo_predictions(gp)
    nrmse, log_score, coverage = compute_metrics(y, mu_loo, var_loo)
    print(f"\nLOO diagnostics:")
    print(f"  NRMSE    : {nrmse:.4f}")
    print(f"  Log-score: {log_score:.4f}")
    print(f"  Coverage : {coverage:.3f}  (target ~0.95)")

    # ------------------------------------------------------------------
    # 4. Save outputs
    # ------------------------------------------------------------------
    metrics_df = pd.DataFrame(
        [[nrmse, log_score, coverage]],
        columns=["NRMSE_LOO", "log_score_LOO", "coverage_95_LOO"]
    )
    metrics_path = os.path.join(args.output, "metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved  : {metrics_path}")

    plot_base = os.path.join(args.output, "insample_prediction")
    plot_insample(y, mu_loo, var_loo, plot_base)
    print(f"Plot saved     : {plot_base}.png / .pdf")

    loo_base = os.path.join(args.output, "loo_prediction")
    plot_loo(gp, X, y, PARAM_NAMES, loo_base)
    print(f"LOO plot saved : {loo_base}.png / .pdf")

    pkl_path = os.path.join(args.output, "gp_emulator.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(gp, f)
    print(f"Emulator saved : {pkl_path}")

    # ------------------------------------------------------------------
    # 5. Demonstrate prediction on 5 new parameter sets
    # ------------------------------------------------------------------
    print("\n--- Example: predict on 5 new parameter sets ---")
    X_new = X[:5] + np.random.randn(5, X.shape[1]) * 0.01
    mean_new, var_new = gp.predict(X_new)
    for i in range(5):
        print(f"  sample {i}: mean={mean_new[i]:.4f}  "
              f"+-2sigma=[{mean_new[i]-2*var_new[i]**0.5:.4f}, "
              f"{mean_new[i]+2*var_new[i]**0.5:.4f}]")


if __name__ == "__main__":
    main()
