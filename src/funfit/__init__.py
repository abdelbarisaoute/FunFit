"""
FunFit: phenomenological fitting functions for experimental data.
"""

from funfit.fitting import (
    FitResult,
    fit_stretched_exponential,
)
from funfit.models import (
    StretchedExponential,
    stretched_exponential,
)


__version__ = "0.1.0"

__all__ = [
    "FitResult",
    "StretchedExponential",
    "fit_stretched_exponential",
    "stretched_exponential",
]