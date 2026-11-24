"""Example: fit a GP emulator to JULES ensemble data and evaluate it.

Usage
-----
    python jules_emulation_example.py [--rbf] [--degree 0] [--n_restarts 15]
                                      [--output ./output]

The script:
  1. Loads JULES ensemble inputs (X) and outputs (y) from CSV files.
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Fit a GP emulator to JULES data.")
    p.add_argument("--output",     type=str,  default="./output",
                   help="Output folder (created if it does not exist).")
    p.add_argument("--x_file",     type=str,  default="julesDataUpdate/X_l2.csv",
                   help="CSV of JULES ensemble inputs (one sample per row).")
    p.add_argument("--y_file",     type=str,  default="julesDataUpdate/y_l2.csv",
                   help="CSV of JULES ensemble outputs (single column).")
    p.add_argument("--rbf",        type=lambda s: s.lower() == "true",
                   default=True,
                   help="True = isotropic RBF kernel; False = ARD kernel.")
    p.add_argument("--degree",     type=int,  default=0,
                   help="Polynomial mean degree: -1=none, 0=const, 1=linear, 2=quadratic.")
    p.add_argument("--n_restarts", type=int,  default=15,
                   help="Number of random restarts for hyperparameter optimisation.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, mean, var):
    """Return NRMSE, mean log-score, and ±2σ coverage probability."""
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
    """Draw black ±2σ bars with tick-mark caps at every point."""
    for j in range(len(x_vals)):
        # Vertical line
        ax.plot([x_vals[j], x_vals[j]], [lower[j], upper[j]],
                "-", color="black", alpha=alpha, lw=lw,
                solid_capstyle="butt", zorder=2)
        # Caps (horizontal tick marks at top and bottom)
        ax.plot(x_vals[j], upper[j], "_", color="black",
                alpha=alpha, lw=lw, ms=cap_ms, zorder=2)
        ax.plot(x_vals[j], lower[j], "_", color="black",
                alpha=alpha, lw=lw, ms=cap_ms, zorder=2)


def plot_loo(gp, X, y_true, param_names, base_path, ncols=4):
    """LOO diagnostic: one subplot per input parameter.

    x-axis : normalised parameter value (column of X, assumed already in [0,1])
    y-axis : LOO GP prediction ± 2σ
    Bars   : black with tick-mark caps
    Green  : true value within ±2σ LOO interval
    Red    : true value outside ±2σ LOO interval

    Saves both <base_path>.png and <base_path>.pdf.

    Parameters
    ----------
    gp          : fitted GPEmulator
    X           : ndarray (n, k)  — training inputs (normalised [0,1])
    y_true      : ndarray (n,)
    param_names : list of str, length k
    base_path   : output path without extension
    ncols       : number of subplot columns (default 4)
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

        # Black interval bars with caps
        _draw_interval_bars(ax, x_i, lower, upper)

        # Dots: green within, red outside
        ax.scatter(x_i[within],  mu_loo[within],
                   c="green", s=20, zorder=3)
        ax.scatter(x_i[~within], mu_loo[~within],
                   c="red",   s=20, zorder=3)

        ax.set_xlabel(param_names[col], fontsize=8)
        ax.set_ylabel("GP LOO prediction", fontsize=7)
        ax.tick_params(labelsize=7)

    # Hide unused subplots
    for idx in range(k, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Leave-one-out GP predictions (green = within ±2σ, red = outside)",
                 fontsize=10, y=1.01)
    plt.tight_layout()
    _save_fig(fig, base_path)


def plot_insample(y_true, mean, var, base_path):
    """Scatter: simulator output vs LOO GP prediction with ±2σ bars.

    Bars   : black with tick-mark caps
    Green  : true value within ±2σ interval
    Red    : true value outside ±2σ interval

    Saves both <base_path>.png and <base_path>.pdf.
    """
    upper  = mean + 2.0 * np.sqrt(var)
    lower  = mean - 2.0 * np.sqrt(var)
    within = (y_true >= lower) & (y_true <= upper)

    fig, ax = plt.subplots(figsize=(8, 7))

    # Black interval bars with caps
    _draw_interval_bars(ax, y_true, lower, upper)

    # 1:1 reference line
    ax.plot(y_true, y_true, "k-", lw=1.2, label="1:1 line", zorder=3)

    # Dots: green within, red outside
    ax.scatter(y_true[within],  mean[within],
               c="green", s=25, zorder=4, label="Within ±2σ")
    ax.scatter(y_true[~within], mean[~within],
               c="red",   s=25, zorder=4, label="Outside ±2σ")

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
    print(f"Kernel        : {'RBF (isotropic)' if args.rbf else 'ARD (per-dimension)'}")
    print(f"Mean degree   : {args.degree}")
    print(f"Restarts      : {args.n_restarts}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    X = np.array(pd.read_csv(args.x_file))
    y = np.array(pd.read_csv(args.y_file)).ravel()
    print(f"\nData loaded: X {X.shape}, y {y.shape}")

    # ------------------------------------------------------------------
    # 2. Fit emulator
    # ------------------------------------------------------------------
    t0 = time.time()
    gp = GPEmulator(X, y, degree=args.degree, rbf=args.rbf)
    gp = fit_GP(gp, n_restarts=args.n_restarts)
    elapsed = time.time() - t0
    print(f"Fitting complete in {elapsed:.1f}s")

    if gp.theta is None:
        print("ERROR: fitting failed — no valid hyperparameters found.")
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
    print(f"  Coverage : {coverage:.3f}  (target ≈ 0.95)")

    # ------------------------------------------------------------------
    # 4. Save outputs
    # ------------------------------------------------------------------
    # Metrics CSV
    metrics_df = pd.DataFrame(
        [[nrmse, log_score, coverage]],
        columns=["NRMSE_LOO", "log_score_LOO", "coverage_95_LOO"]
    )
    metrics_path = os.path.join(args.output, "metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved  : {metrics_path}")

    # LOO prediction vs simulator plot (saves .png and .pdf)
    plot_base = os.path.join(args.output, "insample_prediction")
    plot_insample(y, mu_loo, var_loo, plot_base)
    print(f"Plot saved     : {plot_base}.png / .pdf")

    # LOO diagnostic plot — one panel per input parameter (saves .png and .pdf)
    param_names = list(pd.read_csv(args.x_file).columns)
    loo_base = os.path.join(args.output, "loo_prediction")
    plot_loo(gp, X, y, param_names, loo_base)
    print(f"LOO plot saved : {loo_base}.png / .pdf")

    # Fitted emulator (pickle) — ready for use in HM
    pkl_path = os.path.join(args.output, "gp_emulator.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(gp, f)
    print(f"Emulator saved : {pkl_path}")

    # ------------------------------------------------------------------
    # 5. Demonstrate prediction on new data
    # ------------------------------------------------------------------
    print("\n--- Example: predict on 5 new parameter sets ---")
    X_new = X[:5] + np.random.randn(5, X.shape[1]) * 0.01   # small perturbations
    mean_new, var_new = gp.predict(X_new)
    for i in range(5):
        print(f"  sample {i}: mean={mean_new[i]:.4f}  ±2σ=[{mean_new[i]-2*var_new[i]**0.5:.4f}, "
              f"{mean_new[i]+2*var_new[i]**0.5:.4f}]")


if __name__ == "__main__":
    main()
