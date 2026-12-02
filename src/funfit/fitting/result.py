from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from funfit.diagnostics import (
    residuals,
    root_mean_squared_error,
)
from funfit.initialization import InitializationResult
from funfit.models.base import BaseModel
from funfit.parameters import ParameterSet


FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class FitResult:
    """
    Structured result of a FunFit optimization.
    """

    model: BaseModel
    parameters: ParameterSet
    initialization: InitializationResult
    x: ArrayLike
    observed: ArrayLike
    predicted: ArrayLike
    covariance: ArrayLike | None
    success: bool
    message: str
    number_of_evaluations: int | None = None
    warnings: tuple[str, ...] = ()

    raw_residuals: FloatArray = field(
        init=False
    )

    rmse: float = field(
        init=False
    )

    def __post_init__(self) -> None:
        """
        Validate arrays and calculate residual diagnostics.
        """
        self.x = self._validate_array(
            self.x,
            name="x",
        )

        self.observed = self._validate_array(
            self.observed,
            name="observed",
        )

        self.predicted = self._validate_array(
            self.predicted,
            name="predicted",
        )

        if not (
            self.x.size
            == self.observed.size
            == self.predicted.size
        ):
            raise ValueError(
                "x, observed, and predicted must have "
                "the same length."
            )

        if not isinstance(self.success, bool):
            raise TypeError(
                "success must be Boolean."
            )

        if not isinstance(self.message, str):
            raise TypeError(
                "message must be a string."
            )

        if self.number_of_evaluations is not None:
            if isinstance(
                self.number_of_evaluations,
                bool,
            ):
                raise TypeError(
                    "number_of_evaluations must be an integer "
                    "or None."
                )

            if not isinstance(
                self.number_of_evaluations,
                int,
            ):
                raise TypeError(
                    "number_of_evaluations must be an integer "
                    "or None."
                )

            if self.number_of_evaluations < 0:
                raise ValueError(
                    "number_of_evaluations cannot be negative."
                )

        self.warnings = tuple(self.warnings)

        self.raw_residuals = residuals(
            self.observed,
            self.predicted,
        )

        self.rmse = root_mean_squared_error(
            self.observed,
            self.predicted,
        )

        if self.covariance is not None:
            covariance_array = np.asarray(
                self.covariance,
                dtype=float,
            )

            if covariance_array.ndim != 2:
                raise ValueError(
                    "covariance must be two-dimensional."
                )

            self.covariance = covariance_array

    @property
    def parameter_values(
        self,
    ) -> dict[str, float]:
        """
        Return fitted parameter values by name.
        """
        return self.parameters.to_mapping()

    @property
    def initial_values(
        self,
    ) -> dict[str, float]:
        """
        Return automatically estimated initial values.
        """
        return dict(
            self.initialization.values
        )

    @property
    def standard_errors(
        self,
    ) -> dict[str, float | None]:
        """
        Return parameter standard errors by name.
        """
        return {
            parameter.name: parameter.stderr
            for parameter in self.parameters
        }

    def summary(self) -> str:
        """
        Return a readable textual fit summary.
        """
        lines = [
            f"Model: {self.model.display_name}",
            f"Success: {self.success}",
            f"Message: {self.message}",
            "",
            "Parameters:",
        ]

        for parameter in self.parameters:
            if parameter.stderr is None:
                standard_error_text = "unavailable"
            else:
                standard_error_text = (
                    f"{parameter.stderr:.6g}"
                )

            lines.append(
                f"  {parameter.name}: "
                f"{parameter.value:.6g} "
                f"(initial={parameter.initial_value:.6g}, "
                f"stderr={standard_error_text})"
            )

        lines.extend(
            [
                "",
                f"RMSE: {self.rmse:.6g}",
                (
                    "Function evaluations: "
                    f"{self.number_of_evaluations}"
                ),
            ]
        )

        if self.warnings:
            lines.append("")
            lines.append("Warnings:")

            for warning in self.warnings:
                lines.append(
                    f"  - {warning}"
                )

        return "\n".join(lines)

    @staticmethod
    def _validate_array(
        values: ArrayLike,
        *,
        name: str,
    ) -> FloatArray:
        """
        Convert and validate one result array.
        """
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"{name} must contain numerical values."
            ) from error

        if array.ndim != 1:
            raise ValueError(
                f"{name} must be one-dimensional."
            )

        if array.size == 0:
            raise ValueError(
                f"{name} cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} must contain only finite values."
            )

        return array