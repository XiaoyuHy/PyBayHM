"""Sensitivity analysis for History Matching.

Computes GAM-based main effects (variance of fitted values / total variance)
for each input parameter, for each output target.

Requires: pygam  (pip install pygam)

Functions
---------
main_effects                 : compute GAM main effects for all parameters and targets
plot_main_effects            : bar charts of main effects (one panel per target)
plot_main_effects_by_param   : bar charts of main effects (one panel per parameter)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend

try:
    from pygam import LinearGAM, s
    _HAS_PYGAM = True
except ImportError:
    _HAS_PYGAM = False


# ---------------------------------------------------------------------------
# Main effects
# ---------------------------------------------------------------------------

def main_effects(X: pd.DataFrame, y: pd.DataFrame,
                  target_names: list = None) -> pd.DataFrame:
    """Compute GAM-based main effects for each parameter × target combination.

    Main effect for parameter i on target j:
        Var(GAM_i fitted values) / Var(y_j)

    Equivalent to the sensitivity analysis loop in the R script.

    Parameters
    ----------
    X            : DataFrame (n, k)  inputs (physical or scaled — values don't matter)
    y            : DataFrame (n, t)  simulator outputs
    target_names : list of str, optional  — subset of y columns (default: all)

    Returns
    -------
    DataFrame (k, t)  with main effects; index = parameter names, columns = target names.
    """
    if not _HAS_PYGAM:
        raise ImportError("pygam is required for sensitivity analysis.  "
                          "Install it with:  pip install pygam")

    if target_names is None:
        target_names = list(y.columns)

    param_names = list(X.columns)
    effects = pd.DataFrame(index=param_names, columns=target_names, dtype=float)

    for t_name in target_names:
        y_t = y[t_name].values.astype(float)
        var_y = np.var(y_t)
        for p_name in param_names:
            x_i = X[p_name].values.reshape(-1, 1).astype(float)
            gam = LinearGAM(s(0)).fit(x_i, y_t)
            fitted = gam.predict(x_i)
            effects.loc[p_name, t_name] = np.var(fitted) / var_y if var_y > 0 else 0.0

    return effects


def sensitivity_rankings(effects: pd.DataFrame) -> pd.DataFrame:
    """Rank parameters by main effect for each target (descending).

    Parameters
    ----------
    effects : DataFrame (k, t)  from main_effects()

    Returns
    -------
    DataFrame (k, t)  — parameter names in rank order per column.
    """
    rankings = pd.DataFrame(index=range(len(effects)), columns=effects.columns)
    for col in effects.columns:
        rankings[col] = effects[col].sort_values(ascending=False).index.values
    return rankings


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_main_effects(effects: pd.DataFrame,
                       base_path: str,
                       ncols: int = 3):
    """Bar charts of main effects — one panel per target.

    Saves both <base_path>.png and <base_path>.pdf.

    Parameters
    ----------
    effects   : DataFrame (k, t)  from main_effects()
    base_path : str  output path without extension
    ncols     : int  subplot columns (default 3)
    """
    import math
    target_names = list(effects.columns)
    n_targets    = len(target_names)
    nrows        = math.ceil(n_targets / ncols)

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 5, nrows * 4))
    axes = np.array(axes).ravel()

    for idx, t_name in enumerate(target_names):
        ax  = axes[idx]
        vals = effects[t_name].astype(float)
        order = vals.sort_values(ascending=False)
        ax.bar(range(len(order)), order.values, color="steelblue", edgecolor="black")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order.index, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Main Effect", fontsize=9)
        ax.set_title(t_name, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)

    for idx in range(n_targets, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("GAM-based Sensitivity Analysis — Main Effects",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(base_path + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(base_path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_main_effects_by_param(effects: pd.DataFrame,
                                base_path: str,
                                ncols: int = 4):
    """Bar charts of main effects — one panel per input parameter.

    Each panel shows that parameter's main effect on every output target,
    sorted descending. Bars are black; x-axis labels are target names.
    Layout mirrors the LOO diagnostic plots.

    Saves both <base_path>.png and <base_path>.pdf.

    Parameters
    ----------
    effects   : DataFrame (k, t)  from main_effects()
                index = parameter names, columns = target names
    base_path : str  output path without extension
    ncols     : int  subplot columns (default 4)
    """
    import math
    param_names  = list(effects.index)
    n_params     = len(param_names)
    nrows        = math.ceil(n_params / ncols)

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 3.5, nrows * 3.0))
    axes = np.array(axes).ravel()

    for idx, p_name in enumerate(param_names):
        ax   = axes[idx]
        vals = effects.loc[p_name].astype(float).sort_values(ascending=False)
        x    = np.arange(len(vals))

        ax.bar(x, vals.values, color="black", alpha=0.75, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(vals.index, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Main Effect", fontsize=7)
        ax.set_title(p_name, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylim(bottom=0)

    for idx in range(n_params, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("GAM-based Sensitivity — Main Effects by Parameter",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(base_path + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(base_path + ".pdf", bbox_inches="tight")
    plt.close(fig)
