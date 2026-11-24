"""Gaussian Process emulator for JULES history matching.

Core class: GPEmulator
  - Fits a GP with RBF (isotropic) or ARD (per-dimension) squared-exponential kernel
  - Optional polynomial mean function of configurable degree
  - Analytical GLS mean and gradient-based hyperparameter optimisation
  - predict() returns posterior mean and variance for new inputs

Typical usage
-------------
>>> from GPemulator.emulator import GPEmulator
>>> from GPemulator.fitting import fit_GP
>>> import numpy as np
>>>
>>> X_train = np.random.rand(50, 5)
>>> y_train = np.sin(X_train[:, 0])
>>> gp = GPEmulator(X_train, y_train, degree=0, rbf=True)
>>> gp = fit_GP(gp)
>>> X_test = np.random.rand(10, 5)
>>> mean, var = gp.predict(X_test)
"""

import math
import numpy as np
from scipy import linalg

from .linalg.cholesky import ChoInv, fixed_cholesky
from .linalg.linalg_utils import (
    calc_Ainv, calc_mean_params, calc_A_deriv, logdet_deriv, calc_R,
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _build_design_matrix(X, degree):
    """Build a polynomial design matrix of the given degree.

    Parameters
    ----------
    X : ndarray of shape (n, k)
    degree : int
        0 → constant (intercept only), 1 → linear, 2 → quadratic, etc.
        -1 → empty (no mean function).

    Returns
    -------
    ndarray of shape (n, M)
    """
    n = X.shape[0]
    if degree == -1:
        return np.zeros((n, 0))
    if degree == 0:
        return np.ones((n, 1))
    # degree >= 1: include intercept + X, X^2, ..., X^degree (column-wise)
    cols = [np.ones((n, 1))]
    for d in range(1, degree + 1):
        cols.append(X ** d)
    return np.hstack(cols)


# ---------------------------------------------------------------------------
# Main emulator class
# ---------------------------------------------------------------------------

class GPEmulator:
    """Gaussian Process emulator with squared-exponential kernel.

    Parameters
    ----------
    X_train : ndarray of shape (n, k)
        Training inputs (each row is one sample).
    y_train : ndarray of shape (n,)
        Training targets.
    degree : int, default 0
        Degree of the polynomial mean function.
        0 = constant, 1 = linear, 2 = quadratic, -1 = no mean term.
    rbf : bool, default True
        If True, use a single isotropic length-scale (RBF kernel).
        If False, use one length-scale per input dimension (ARD kernel).
    with_prior : bool, default False
        If True, add a Gamma prior on the length-scale and nugget
        hyperparameters to the log-posterior.
    prior_shape : float, default 1.0
        Shape parameter for the Gamma prior on length-scales.
    prior_rate : float, default 1.0
        Rate parameter for the Gamma prior on length-scales.
    prior_shape_nugget : float, default 1.2
        Shape parameter for the Gamma prior on the nugget.
    prior_rate_nugget : float, default 1.0
        Rate parameter for the Gamma prior on the nugget.
    """

    def __init__(
        self,
        X_train,
        y_train,
        degree=0,
        rbf=True,
        with_prior=False,
        prior_shape=1.0,
        prior_rate=1.0,
        prior_shape_nugget=1.2,
        prior_rate_nugget=1.0,
    ):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float).ravel()
        assert y_train.shape[0] == X_train.shape[0], (
            "X_train and y_train must have the same number of rows"
        )

        self._X_train = X_train
        self._y_train = y_train
        self._degree = degree
        self._dm = _build_design_matrix(X_train, degree)

        self.rbf = rbf
        self.with_prior = with_prior
        self.prior_shape = prior_shape
        self.prior_rate = prior_rate
        self.prior_shape_nugget = prior_shape_nugget
        self.prior_rate_nugget = prior_rate_nugget

        # Set by fit()
        self._theta = None
        self.current_neg_logpost = None
        self.gradient = None
        self.Kinv = None
        self.Ainv = None
        self.Kinv_t_mean = None
        self.coeffs_mean = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def X_train(self):
        return self._X_train

    @property
    def y_train(self):
        return self._y_train

    @property
    def dm(self):
        return self._dm

    @property
    def theta(self):
        return self._theta

    @theta.setter
    def theta(self, theta):
        """Set hyperparameters, triggering a full fit (or reset if None)."""
        if theta is None:
            self._theta = None
            self.current_neg_logpost = None
            self.Kinv = self.Ainv = self.Kinv_t_mean = self.coeffs_mean = None
        else:
            self.fit(np.asarray(theta))

    # ------------------------------------------------------------------
    # Kernel
    # ------------------------------------------------------------------

    def _sq_exp_kernel(self, X, sigma, w, nugget=1e-6):
        """Squared-exponential covariance matrix K(X, X) + nugget * I.

        Parameters
        ----------
        X : ndarray (n, k)
        sigma : float  — marginal variance
        w : ndarray    — length-scale(s); shape (1,) for RBF, (k,) for ARD
        nugget : float — numerical jitter added to diagonal

        Returns
        -------
        ndarray (n, n)
        """
        n, k = X.shape
        w = np.asarray(w).ravel()
        if w.shape[0] == 1:
            w = np.repeat(w, k)
        W = np.diag(1.0 / w ** 2)
        XW = X @ W
        sq_dist = (
            np.sum(XW * X, axis=1, keepdims=True)
            + np.sum(XW * X, axis=1)
            - 2.0 * XW @ X.T
        )
        sq_dist = np.maximum(sq_dist, 0.0)
        return sigma * np.exp(-0.5 * sq_dist) + nugget * np.eye(n)

    def _cross_kernel(self, X1, X2, sigma, w):
        """Cross-covariance K(X1, X2) (no nugget).

        Returns ndarray of shape (n1, n2).
        """
        w = np.asarray(w).ravel()
        k = X1.shape[1]
        if w.shape[0] == 1:
            w = np.repeat(w, k)
        W = np.diag(1.0 / w ** 2)
        sq_dist = (
            np.sum((X1 @ W) * X1, axis=1, keepdims=True)
            + np.sum((X2 @ W) * X2, axis=1)
            - 2.0 * (X1 @ W) @ X2.T
        )
        sq_dist = np.maximum(sq_dist, 0.0)
        return sigma * np.exp(-0.5 * sq_dist)

    # ------------------------------------------------------------------
    # Log-posterior and gradient
    # ------------------------------------------------------------------

    def _log_prior(self, log_w, log_nugget):
        """Log Gamma prior on length-scales and nugget (in log space)."""
        p = self.prior_shape
        r = self.prior_rate
        pn = self.prior_shape_nugget
        rn = self.prior_rate_nugget
        m = len(log_w)
        return (
            np.sum(p * log_w - r * np.exp(log_w))
            + m * (p * np.log(r) - math.lgamma(p))
            + pn * log_nugget - rn * np.exp(log_nugget)
            + pn * np.log(rn) - math.lgamma(pn)
        )

    def fit(self, theta, OMEGA=1e-6):
        """Compute log-posterior and gradient for given log-hyperparameters.

        Hyperparameter vector layout:
            theta[0]      : log(sigma)   — log marginal variance
            theta[1:-1]   : log(w)       — log length-scale(s)
            theta[-1]     : log(nugget)  — log observation noise

        This method caches all quantities needed for prediction.
        """
        theta = np.asarray(theta, dtype=float)
        self._theta = theta

        log_sigma   = theta[0]
        log_w       = theta[1:-1]
        log_nugget  = theta[-1]

        sigma   = np.exp(log_sigma)
        w       = np.exp(log_w)
        nugget  = np.exp(log_nugget)

        n = self._X_train.shape[0]
        X = self._X_train
        y = self._y_train
        H = self._dm

        # Covariance matrix: K + nugget*I + OMEGA*I
        C = self._sq_exp_kernel(X, sigma, w, nugget=nugget + OMEGA)

        L = fixed_cholesky(C)
        self.Kinv = ChoInv(L)
        self.Ainv = calc_Ainv(self.Kinv, H)

        Kinv_y       = self.Kinv.solve(y)
        H_Kinv_y     = H.T @ Kinv_y
        self.coeffs_mean  = calc_mean_params(self.Ainv, Kinv_y, H)
        mu_train          = H @ self.coeffs_mean
        self.Kinv_t_mean  = self.Kinv.solve(y - mu_train)

        # Log-posterior
        log_like = -0.5 * (
            y @ Kinv_y
            - H_Kinv_y @ self.Ainv.solve(H_Kinv_y)
            + self.Kinv.logdet()
            + self.Ainv.logdet()
        )
        if self.with_prior:
            log_like += self._log_prior(log_w, log_nugget)

        # Gradients — build dC/d(log_theta) for each hyperparameter
        K_no_nug = C - np.diag(np.full(n, OMEGA + nugget))  # pure RBF part
        grad_C = [K_no_nug]  # dC/d(log_sigma) = K (without nugget)

        if len(log_w) == 1:                   # isotropic RBF
            sq_dist = np.sum(X * X, axis=1, keepdims=True) + np.sum(X * X, axis=1) - 2.0 * X @ X.T
            grad_C.append(K_no_nug * np.maximum(sq_dist, 0.0) / np.exp(log_w[0]) ** 2)
        else:                                  # ARD
            for i in range(len(log_w)):
                diff_i = (X[:, i:i+1] - X[:, i]) ** 2
                grad_C.append(K_no_nug * diff_i / np.exp(log_w[i]) ** 2)

        grad_C.append(np.diag(np.full(n, nugget)))  # dC/d(log_nugget)

        # Gradient of log-posterior
        Kinv_H_Ainv_H_Kinv_y = self.Kinv.solve(H @ self.Ainv.solve(H.T @ Kinv_y))
        grad_A = [calc_A_deriv(self.Kinv, H, dC) for dC in grad_C]

        grads = np.zeros(len(grad_C))
        for i, dC in enumerate(grad_C):
            grads[i] = -0.5 * (
                - Kinv_y @ (dC @ Kinv_y)
                + 2.0 * Kinv_y @ (dC @ Kinv_H_Ainv_H_Kinv_y)
                - Kinv_H_Ainv_H_Kinv_y @ (dC @ Kinv_H_Ainv_H_Kinv_y)
                + logdet_deriv(self.Kinv, dC)
                + logdet_deriv(self.Ainv, grad_A[i])
            )

        if self.with_prior:
            grad_prior_w      = self.prior_shape - self.prior_rate * w
            grads[1:-1]      += grad_prior_w
            grads[-1]        += self.prior_shape_nugget - self.prior_rate_nugget * nugget

        self.current_neg_logpost = -log_like
        self.gradient = -grads

    def neg_logpost_and_grad(self, theta):
        """Return (negative log-posterior, gradient) for use with scipy.optimize."""
        self.fit(theta)
        return self.current_neg_logpost, self.gradient

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X_test, y_test=None):
        """Predict at new input locations.

        Parameters
        ----------
        X_test : ndarray of shape (n_test, k)
        y_test : ndarray of shape (n_test,), optional
            If provided, also returns coverage probability (fraction of
            test targets within the ±2σ predictive interval).

        Returns
        -------
        mean : ndarray of shape (n_test,)
        var  : ndarray of shape (n_test,)
            Posterior predictive variance (GP variance + nugget).
        coverage : float, optional
            Fraction of y_test within ±2σ (only when y_test is given).
        """
        if self._theta is None:
            raise RuntimeError("GP has not been fitted yet — call fit_GP() first.")

        X_test = np.asarray(X_test, dtype=float)
        n_test = X_test.shape[0]

        log_sigma  = self._theta[0]
        log_w      = self._theta[1:-1]
        log_nugget = self._theta[-1]
        sigma      = np.exp(log_sigma)
        w          = np.exp(log_w)
        nugget     = np.exp(log_nugget)

        H_test = _build_design_matrix(X_test, self._degree)

        K_star      = self._cross_kernel(self._X_train, X_test, sigma, w)   # (n, n_test)
        mu_star     = H_test @ self.coeffs_mean + K_star.T @ self.Kinv_t_mean

        LKinv_Kstar = self.Kinv.solve_L(K_star)                             # (n, n_test)
        Kinv_Kstar  = self.Kinv.solve(K_star)
        R           = calc_R(Kinv_Kstar, self._dm, H_test)
        LAinv_R     = self.Ainv.solve_L(R)

        v_star = (
            sigma
            - np.sum(LKinv_Kstar ** 2, axis=0)
            + np.sum(LAinv_R ** 2, axis=0)
        )
        v_star = np.maximum(v_star, 1e-9)
        total_var = v_star + nugget

        if y_test is not None:
            y_test = np.asarray(y_test, dtype=float).ravel()
            upper = mu_star + 2.0 * np.sqrt(total_var)
            lower = mu_star - 2.0 * np.sqrt(total_var)
            coverage = np.mean((y_test >= lower) & (y_test <= upper))
            return mu_star, total_var, float(coverage)

        return mu_star, total_var
