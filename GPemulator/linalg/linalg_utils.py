"""Linear algebra helpers for GP mean and covariance computations."""

import numpy as np
from .cholesky import ChoInv, fixed_cholesky


def calc_Ainv(Kinv, dm):
    """Compute and invert A = H^T K^{-1} H.

    Parameters
    ----------
    Kinv : ChoInv
    dm : ndarray of shape (n, M)
        Design matrix.

    Returns
    -------
    ChoInv
        Factorized inverse of A.
    """
    assert isinstance(Kinv, ChoInv)
    A = np.dot(dm.T, Kinv.solve(dm))
    return ChoInv(fixed_cholesky(A))


def calc_mean_params(Ainv, Kinv_t, dm):
    """Compute analytical mean coefficients beta_hat = A^{-1} H^T K^{-1} y.

    Parameters
    ----------
    Ainv : ChoInv
    Kinv_t : ndarray of shape (n,)
        K^{-1} y
    dm : ndarray of shape (n, M)

    Returns
    -------
    ndarray of shape (M,)
    """
    assert isinstance(Ainv, ChoInv)
    return Ainv.solve(np.dot(dm.T, Kinv_t))


def calc_A_deriv(Kinv, dm, dKdtheta):
    """Compute dA/dtheta = -H^T K^{-1} (dK/dtheta) K^{-1} H.

    Parameters
    ----------
    Kinv : ChoInv
    dm : ndarray of shape (n, M)
    dKdtheta : ndarray of shape (n, n)

    Returns
    -------
    ndarray of shape (M, M)
    """
    assert isinstance(Kinv, ChoInv)
    return -np.dot(dm.T, Kinv.solve(np.dot(dKdtheta, Kinv.solve(dm))))


def calc_R(Kinv_Ktest, dm, dmtest):
    """Compute R = H_*^T - H^T K^{-1} K_* for predictive variance correction.

    Parameters
    ----------
    Kinv_Ktest : ndarray of shape (n, n_test)
    dm : ndarray of shape (n, M)
    dmtest : ndarray of shape (n_test, M)

    Returns
    -------
    ndarray of shape (M, n_test)
    """
    return dmtest.T - np.dot(dm.T, Kinv_Ktest)


def logdet_deriv(Kinv, dKdtheta):
    """Compute tr(K^{-1} dK/dtheta), the derivative of log|K|.

    Parameters
    ----------
    Kinv : ChoInv
    dKdtheta : ndarray of shape (n, n)

    Returns
    -------
    float
    """
    assert isinstance(Kinv, ChoInv)
    return np.trace(Kinv.solve(dKdtheta))
