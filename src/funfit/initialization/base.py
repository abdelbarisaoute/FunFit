from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray

from funfit.initialization.result import InitializationResult
from funfit.models.base import BaseModel


FloatArray = NDArray[np.float64]


class BaseInitializer(ABC):
    """
    Abstract interface for FunFit parameter initializers.

    An initializer examines experimental data and produces:

    - initial parameter values;
    - suggested lower bounds;
    - suggested upper bounds;
    - diagnostics;
    - initialization warnings.

    It does not perform numerical optimization.
    """

    name: str

    @abstractmethod
    def initialize(
        self,
        model: BaseModel,
        x: ArrayLike,
        y: ArrayLike,
    ) -> InitializationResult:
        """
        Estimate initial parameter values and working bounds.
        """
        raise NotImplementedError

    @staticmethod
    def prepare_data(
        x: ArrayLike,
        y: ArrayLike,
        *,
        minimum_points: int = 4,
    ) -> tuple[FloatArray, FloatArray, tuple[str, ...]]:
        """
        Convert, clean, validate, and sort paired observations.

        Non-finite observation pairs are removed. The remaining data are
        returned in ascending order of x.

        Parameters
        ----------
        x:
            Independent-variable observations.

        y:
            Dependent-variable observations.

        minimum_points:
            Minimum number of valid paired observations required.

        Returns
        -------
        tuple
            Cleaned x array, cleaned y array, and warning messages.
        """
        try:
            x_array = np.asarray(x, dtype=float)
            y_array = np.asarray(y, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "x and y must contain numerical values."
            ) from error

        if x_array.ndim != 1:
            raise ValueError("x must be one-dimensional.")

        if y_array.ndim != 1:
            raise ValueError("y must be one-dimensional.")

        if x_array.size != y_array.size:
            raise ValueError(
                "x and y must contain the same number of observations."
            )

        if x_array.size == 0:
            raise ValueError("x and y cannot be empty.")

        if minimum_points < 1:
            raise ValueError(
                "minimum_points must be at least one."
            )

        warnings: list[str] = []

        finite_mask = (
            np.isfinite(x_array)
            & np.isfinite(y_array)
        )

        removed_count = int(
            x_array.size - np.count_nonzero(finite_mask)
        )

        if removed_count:
            warnings.append(
                f"Removed {removed_count} non-finite observation "
                "pair(s) before initialization."
            )

        x_clean = x_array[finite_mask]
        y_clean = y_array[finite_mask]

        if x_clean.size < minimum_points:
            raise ValueError(
                f"At least {minimum_points} finite observation pairs "
                f"are required; received {x_clean.size}."
            )

        order = np.argsort(x_clean, kind="stable")

        if not np.array_equal(
            order,
            np.arange(x_clean.size),
        ):
            warnings.append(
                "Observations were sorted by the independent variable."
            )

        x_clean = x_clean[order]
        y_clean = y_clean[order]

        return (
            np.asarray(x_clean, dtype=float),
            np.asarray(y_clean, dtype=float),
            tuple(warnings),
        )