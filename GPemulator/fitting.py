"""Hyperparameter optimisation for GPEmulator.

fit_GP() runs multiple random restarts of L-BFGS-B minimisation on the
negative log-posterior and sets the best-found hyperparameters on the
emulator object.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import LinAlgError


def fit_GP(gp, n_restarts=3, method="L-BFGS-B"):
    """Fit a GPEmulator by optimising its log-posterior over hyperparameters.

    Runs ``n_restarts`` random initialisations and keeps the solution with
    the lowest negative log-posterior.

    Parameters
    ----------
    gp : GPEmulator
        An unfitted (or previously fitted) emulator instance.
    n_restarts : int, default 15
        Number of random restarts.
    method : str, default 'L-BFGS-B'
        Scipy minimisation method (must support ``jac=True``).

    Returns
    -------
    GPEmulator
        The same object with theta set to the best-found hyperparameters.
    """
    n_len_scales = 1 if gp.rbf else gp.X_train.shape[1]

    best_val   = np.inf
    best_theta = None

    np.seterr(divide="raise", over="raise", invalid="raise")

    for i in range(n_restarts):
        print(f"    restart {i+1}/{n_restarts} ...", end=" ", flush=True)
        try:
            # Random initial hyperparameters (log-space)
            theta0 = np.concatenate([
                np.log(np.random.gamma(1.2, 0.5, 1)),                # log sigma
                np.log(np.random.gamma(1.0, np.sqrt(n_len_scales),   # log w
                                       n_len_scales)),
                np.log(np.random.gamma(1.2, 1.0, 1)),                # log nugget
            ])
            result = minimize(
                fun=gp.neg_logpost_and_grad,
                x0=theta0,
                method=method,
                jac=True,
            )
            if result.fun < best_val:
                best_val   = result.fun
                best_theta = result.x
                print(f"best so far ({best_val:.3f})", flush=True)
            else:
                print(f"({result.fun:.3f})", flush=True)
        except (LinAlgError, FloatingPointError):
            print("failed", flush=True)
            continue

    if best_theta is None:
        print("Warning: all optimisation restarts failed — GP theta not set.")
        gp.theta = None
    else:
        gp.fit(best_theta)

    return gp
