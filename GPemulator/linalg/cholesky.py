"""Cholesky factorization utilities for GP covariance matrices."""

import numpy as np
from scipy import linalg
from scipy.linalg import lapack, cho_solve, solve_triangular


class ChoInv:
    """Cholesky-factorized matrix supporting efficient linear solves and log-determinant.

    Parameters
    ----------
    L : ndarray of shape (n, n)
        Lower-triangular Cholesky factor of the target matrix.
    """

    def __init__(self, L):
        L = np.array(L)
        assert L.ndim == 2 and L.shape[0] == L.shape[1], "L must be a square 2D array"
        self.L = L

    def solve(self, b):
        """Solve Ax = b using the stored Cholesky factor."""
        if self.L.shape == (0, 0) or np.any(np.array(b.shape, dtype=int) == 0):
            return np.zeros(b.shape)
        if self.L.shape == (1, 1):
            assert self.L[0, 0] != 0.0, "L must be nonzero"
            return b / self.L[0, 0] ** 2
        return cho_solve((self.L, True), b)

    def solve_L(self, b):
        """Solve Lx = b (triangular solve with the Cholesky factor)."""
        if self.L.shape == (0, 0) or np.any(np.array(b.shape, dtype=int) == 0):
            return np.zeros(b.shape)
        if self.L.shape == (1, 1):
            assert self.L[0, 0] != 0.0, "L must be nonzero"
            return b / self.L[0, 0]
        return solve_triangular(self.L, b, lower=True)

    def logdet(self):
        """Return log|A| = 2 * sum(log(diag(L)))."""
        if self.L.shape == (0, 0):
            return 0.0
        return 2.0 * np.sum(np.log(np.diag(self.L)))


class ChoInvPivot(ChoInv):
    """Pivoted Cholesky factorization for potentially singular matrices.

    Parameters
    ----------
    L : ndarray of shape (n, n)
        Lower-triangular Cholesky factor.
    P : array-like of int
        Pivot indices from the pivoted decomposition.
    """

    def __init__(self, L, P):
        super().__init__(L)
        assert len(P) == self.L.shape[0], "Pivot length must match matrix size"
        self.P = P

    def solve(self, b):
        """Solve Ax = b with pivoting."""
        if self.L.shape == (0, 0) or np.any(np.array(b.shape, dtype=int) == 0):
            return np.zeros(b.shape)
        if self.L.shape == (1, 1):
            assert self.L[0, 0] != 0.0
            return b / self.L[0, 0] ** 2
        try:
            return cho_solve((self.L, True), b[self.P])[_pivot_transpose(self.P)]
        except (IndexError, ValueError):
            raise ValueError("Bad values for pivot matrix in pivot_cho_solve")

    def solve_L(self, b):
        """Solve Lx = b with pivoting."""
        if self.L.shape == (0, 0) or np.any(np.array(b.shape, dtype=int) == 0):
            return np.zeros(b.shape)
        if self.L.shape == (1, 1):
            assert self.L[0, 0] != 0.0
            return b / self.L[0, 0]
        try:
            return solve_triangular(self.L, b[self.P], lower=True)
        except (IndexError, ValueError):
            raise ValueError("Bad values for pivot matrix in pivot_cho_solve")


# ---------------------------------------------------------------------------
# Factorization routines
# ---------------------------------------------------------------------------

def _check_cholesky_inputs(A):
    """Validate that A is a square, symmetric, positive-diagonal matrix."""
    A = np.array(A)
    assert A.ndim == 2 and A.shape[0] == A.shape[1], "A must be square"
    np.testing.assert_allclose(A.T, A)
    if np.any(np.diag(A) <= 0.0):
        raise linalg.LinAlgError("Not positive definite: non-positive diagonal elements")
    return A


def fixed_cholesky(A):
    """Standard Cholesky decomposition (no jitter). Returns lower-triangular L."""
    A = _check_cholesky_inputs(A)
    return linalg.cholesky(A, lower=True)


def jit_cholesky(A, maxtries=5):
    """Jittered Cholesky: adds small diagonal noise if needed for numerical stability.

    Returns
    -------
    L : ndarray
        Lower-triangular Cholesky factor.
    jitter : float
        Amount of diagonal noise added (0.0 if none needed).
    """
    A = _check_cholesky_inputs(A)
    assert int(maxtries) > 0, "maxtries must be a positive integer"
    A = np.ascontiguousarray(A)
    L, info = lapack.dpotrf(A, lower=1)
    if info == 0:
        return L, 0.0
    jitter = np.diag(A).mean() * 1e-6
    for _ in range(maxtries):
        try:
            L = linalg.cholesky(A + np.eye(A.shape[0]) * jitter, lower=True)
            return L, jitter
        except linalg.LinAlgError:
            jitter *= 10
    raise linalg.LinAlgError("Not positive definite, even with jitter.")


def pivot_cholesky(A):
    """Pivoted Cholesky for potentially singular matrices.

    Returns
    -------
    L : ndarray
        Lower-triangular factored matrix.
    P : ndarray of int
        Zero-based pivot indices.
    """
    A = _check_cholesky_inputs(A)
    A = np.ascontiguousarray(A)
    L, P, rank, info = lapack.dpstrf(A, lower=1)
    L = np.tril(L)
    if info < 0:
        raise linalg.LinAlgError("Illegal value in covariance matrix")
    n = A.shape[0]
    idx = np.arange(rank, n)
    divs = np.cumprod(np.arange(rank + 1, n + 1, dtype=np.float64))
    L[idx, idx] = L[rank - 1, rank - 1] / divs
    return L, P - 1


def cholesky_factor(A, nugget, nugget_type="fit"):
    """Unified interface for Cholesky factorization.

    Parameters
    ----------
    A : ndarray
        Symmetric positive definite matrix.
    nugget : float
        Diagonal noise value (used for 'fit' and 'fixed' modes).
    nugget_type : {'fit', 'fixed', 'adaptive', 'pivot'}

    Returns
    -------
    Ainv : ChoInv or ChoInvPivot
    nugget : float
    """
    if nugget_type == "adaptive":
        L, nugget = jit_cholesky(A)
        return ChoInv(L), nugget
    elif nugget_type == "pivot":
        L, P = pivot_cholesky(A)
        return ChoInvPivot(L, P), nugget
    elif nugget_type in ("fit", "fixed"):
        A = A + nugget * np.eye(A.shape[0])
        L = fixed_cholesky(A)
        return ChoInv(L), nugget
    else:
        raise ValueError(f"Unknown nugget_type: {nugget_type!r}")


def _pivot_transpose(P):
    """Return the transpose (inverse permutation) of pivot array P."""
    P = np.array(P)
    assert P.ndim == 1, "pivot matrix must be a 1D array of integers"
    try:
        return np.array([np.where(P == i)[0][0] for i in range(len(P))], dtype=np.int32)
    except IndexError:
        raise ValueError("Bad values for pivot matrix input to pivot_transpose")
