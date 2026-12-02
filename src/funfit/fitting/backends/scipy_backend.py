from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeWarning, curve_fit

from funfit.fitting.backends.base import (
    BackendResult,
    BaseBackend,
)
from funfit.models.base import BaseModel
from funfit.parameters import ParameterSet


FloatArray = NDArray[np.float64]


class ScipyCurveFitBackend(BaseBackend):
    """
    Nonlinear least-squares backend using scipy.optimize.curve_fit.

    Parameters
    ----------
    max_evaluations:
        Maximum number of model evaluations.

    absolute_sigma:
        If True, supplied uncertainties are treated as absolute
        observational standard deviations. If False, they are used
        as relative weights.
    """

    name = "scipy_curve_fit"

    def __init__(
        self,
        *,
        max_evaluations: int = 50_000,
        absolute_sigma: bool = False,
    ) -> None:
        if isinstance(max_evaluations, bool):
            raise TypeError(
                "max_evaluations must be an integer."
            )

        if not isinstance(max_evaluations, int):
            raise TypeError(
                "max_evaluations must be an integer."
            )

        if max_evaluations <= 0:
            raise ValueError(
                "max_evaluations must be positive."
            )

        if not isinstance(absolute_sigma, bool):
            raise TypeError(
                "absolute_sigma must be Boolean."
            )

        self.max_evaluations = max_evaluations
        self.absolute_sigma = absolute_sigma

    def optimize(
        self,
        model: BaseModel,
        x: ArrayLike,
        y: ArrayLike,
        parameters: ParameterSet,
        *,
        uncertainty: ArrayLike | None = None,
    ) -> BackendResult:
        """
        Optimize a model's free parameters.

        Fixed parameters are excluded from optimization but included
        during model evaluation.
        """
        x_array, y_array = self._prepare_data(x, y)

        uncertainty_array = self._prepare_uncertainty(
            uncertainty,
            expected_size=x_array.size,
        )

        if parameters.number_of_free_parameters == 0:
            raise ValueError(
                "At least one model parameter must be free."
            )

        working_parameters = parameters.copy()

        free_names = working_parameters.free_names
        initial_values = working_parameters.free_values()
        lower_bounds, upper_bounds = (
            working_parameters.free_bounds()
        )

        fixed_values = {
            name: float(working_parameters[name].value)
            for name in working_parameters.fixed_names
        }

        def objective_function(
            independent_variable: ArrayLike,
            *free_values: float,
        ) -> FloatArray:
            parameter_values = dict(fixed_values)

            parameter_values.update(
                dict(
                    zip(
                        free_names,
                        free_values,
                        strict=True,
                    )
                )
            )

            return model(
                independent_variable,
                **parameter_values,
            )

        backend_warnings: list[str] = []

        try:
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter(
                    "always",
                    OptimizeWarning,
                )

                (
                    optimized_values,
                    covariance,
                    information,
                    message,
                    status,
                ) = curve_fit(
                    objective_function,
                    x_array,
                    y_array,
                    p0=initial_values,
                    bounds=(
                        lower_bounds,
                        upper_bounds,
                    ),
                    sigma=uncertainty_array,
                    absolute_sigma=self.absolute_sigma,
                    maxfev=self.max_evaluations,
                    full_output=True,
                )

                for warning_record in records:
                    backend_warnings.append(
                        str(warning_record.message)
                    )

        except (
            RuntimeError,
            ValueError,
            FloatingPointError,
        ) as error:
            return BackendResult(
                optimized_parameters=working_parameters,
                covariance=None,
                success=False,
                message=str(error),
                number_of_evaluations=None,
                warnings=tuple(backend_warnings),
            )

        working_parameters.update_from_free_values(
            optimized_values
        )

        covariance_array = np.asarray(
            covariance,
            dtype=float,
        )

        self._assign_standard_errors(
            parameters=working_parameters,
            covariance=covariance_array,
            free_names=free_names,
        )

        success = int(status) in (1, 2, 3, 4)

        number_of_evaluations = information.get("nfev")

        if number_of_evaluations is not None:
            number_of_evaluations = int(
                number_of_evaluations
            )

        return BackendResult(
            optimized_parameters=working_parameters,
            covariance=covariance_array,
            success=success,
            message=str(message),
            number_of_evaluations=number_of_evaluations,
            warnings=tuple(backend_warnings),
        )

    @staticmethod
    def _prepare_data(
        x: ArrayLike,
        y: ArrayLike,
    ) -> tuple[FloatArray, FloatArray]:
        """
        Convert and validate optimizer input arrays.
        """
        try:
            x_array = np.asarray(
                x,
                dtype=float,
            )

            y_array = np.asarray(
                y,
                dtype=float,
            )
        except (TypeError, ValueError) as error:
            raise TypeError(
                "x and y must contain numerical values."
            ) from error

        if x_array.ndim != 1:
            raise ValueError(
                "x must be one-dimensional."
            )

        if y_array.ndim != 1:
            raise ValueError(
                "y must be one-dimensional."
            )

        if x_array.size == 0:
            raise ValueError(
                "x and y cannot be empty."
            )

        if x_array.size != y_array.size:
            raise ValueError(
                "x and y must have the same length."
            )

        if not np.all(np.isfinite(x_array)):
            raise ValueError(
                "x must contain only finite values."
            )

        if not np.all(np.isfinite(y_array)):
            raise ValueError(
                "y must contain only finite values."
            )

        return x_array, y_array

    @staticmethod
    def _prepare_uncertainty(
        uncertainty: ArrayLike | None,
        *,
        expected_size: int,
    ) -> FloatArray | None:
        """
        Validate optional observational uncertainties.
        """
        if uncertainty is None:
            return None

        try:
            uncertainty_array = np.asarray(
                uncertainty,
                dtype=float,
            )
        except (TypeError, ValueError) as error:
            raise TypeError(
                "uncertainty must contain numerical values."
            ) from error

        if uncertainty_array.ndim != 1:
            raise ValueError(
                "uncertainty must be one-dimensional."
            )

        if uncertainty_array.size != expected_size:
            raise ValueError(
                "uncertainty must have the same length as x and y."
            )

        if not np.all(
            np.isfinite(uncertainty_array)
        ):
            raise ValueError(
                "uncertainty must contain only finite values."
            )

        if np.any(uncertainty_array <= 0.0):
            raise ValueError(
                "uncertainty values must be strictly positive."
            )

        return uncertainty_array

    @staticmethod
    def _assign_standard_errors(
        *,
        parameters: ParameterSet,
        covariance: FloatArray,
        free_names: tuple[str, ...],
    ) -> None:
        """
        Assign covariance-derived standard errors.

        Standard errors are obtained from the square roots of the
        covariance diagonal.
        """
        expected_shape = (
            len(free_names),
            len(free_names),
        )

        if covariance.shape != expected_shape:
            return

        variances = np.diag(covariance)

        for name, variance in zip(
            free_names,
            variances,
            strict=True,
        ):
            if (
                np.isfinite(variance)
                and variance >= 0.0
            ):
                parameters[name].set_standard_error(
                    float(np.sqrt(variance))
                )
            else:
                parameters[name].set_standard_error(
                    None
                )