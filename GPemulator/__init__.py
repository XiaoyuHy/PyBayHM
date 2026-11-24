"""GPEmulator — Gaussian Process emulator for JULES history matching.

Public API
----------
GPEmulator   : emulator class (train, predict)
fit_GP       : hyperparameter optimisation
"""

from .emulator import GPEmulator
from .fitting  import fit_GP

__all__ = ["GPEmulator", "fit_GP"]
