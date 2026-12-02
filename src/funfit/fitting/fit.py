from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from funfit.fitting.backends import (
    ScipyCurveFitBackend,
)
from funfit.fitting.result import FitResult
from funfit.initialization import (
    BaseInitializer,
    StretchedExponentialInitializer,
)
from funfit.models import StretchedExponential


FloatArray = NDArray[np.float64]


def fit_stretched_exponential(
    time: ArrayLike,
    observations: ArrayLike,
    *,
    uncertainty: ArrayLike | None = None,
    initializer: StretchedExponentialInitializer | None = None,
    backend: ScipyCurveFitBackend | None = None,
) -> FitResult:
    """
    Fit a stretched exponential using automatic initialization.

    The fitted expression is

        y(t) = A exp[-(t / tau)^beta] + c.

    Initial parameter values and working bounds are generated
    automatically from the supplied observations.
    """
    model = StretchedExponential()

    if initializer is None:
        initializer = (
            StretchedExponentialInitializer()
        )

    if not isinstance(
        initializer,
        StretchedExponentialInitializer,
    ):
        raise TypeError(
            "initializer must be a "
            "StretchedExponentialInitializer."
        )

    if backend is None:
        backend = ScipyCurveFitBackend()

    if not isinstance(
        backend,
        ScipyCurveFitBackend,
    ):
        raise TypeError(
            "backend must be a ScipyCurveFitBackend."
        )

    (
        cleaned_time,
        cleaned_observations,
        preparation_warnings,
    ) = BaseInitializer.prepare_data(
        time,
        observations,
        minimum_points=6,
    )

    cleaned_uncertainty = _prepare_uncertainty(
        time=time,
        observations=observations,
        uncertainty=uncertainty,
    )

    initialization = initializer.initialize(
        model,
        cleaned_time,
        cleaned_observations,
    )

    parameters = initialization.create_parameter_set(
        model
    )

    backend_result = backend.optimize(
        model=model,
        x=cleaned_time,
        y=cleaned_observations,
        parameters=parameters,
        uncertainty=cleaned_uncertainty,
    )

    final_parameters = (
        backend_result.optimized_parameters
    )

    predicted = model(
        cleaned_time,
        **final_parameters.to_mapping(),
    )

    combined_warnings = (
        tuple(preparation_warnings)
        + tuple(initialization.warnings)
        + tuple(backend_result.warnings)
    )

    return FitResult(
        model=model,
        parameters=final_parameters,
        initialization=initialization,
        x=cleaned_time,
        observed=cleaned_observations,
        predicted=predicted,
        covariance=backend_result.covariance,
        success=backend_result.success,
        message=backend_result.message,
        number_of_evaluations=(
            backend_result.number_of_evaluations
        ),
        warnings=combined_warnings,
    )


def _prepare_uncertainty(
    *,
    time: ArrayLike,
    observations: ArrayLike,
    uncertainty: ArrayLike | None,
) -> FloatArray | None:
    """
    Apply data filtering and sorting to uncertainty values.

    This keeps uncertainty values aligned with the cleaned time and
    observation arrays.
    """
    if uncertainty is None:
        return None

    try:
        time_array = np.asarray(
            time,
            dtype=float,
        )

        observations_array = np.asarray(
            observations,
            dtype=float,
        )

        uncertainty_array = np.asarray(
            uncertainty,
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "time, observations, and uncertainty must be numerical."
        ) from error

    if time_array.ndim != 1:
        raise ValueError(
            "time must be one-dimensional."
        )

    if observations_array.ndim != 1:
        raise ValueError(
            "observations must be one-dimensional."
        )

    if uncertainty_array.ndim != 1:
        raise ValueError(
            "uncertainty must be one-dimensional."
        )

    if not (
        time_array.size
        == observations_array.size
        == uncertainty_array.size
    ):
        raise ValueError(
            "time, observations, and uncertainty must have "
            "the same length."
        )

    finite_data_mask = (
        np.isfinite(time_array)
        & np.isfinite(observations_array)
    )

    cleaned_time = time_array[
        finite_data_mask
    ]

    cleaned_uncertainty = uncertainty_array[
        finite_data_mask
    ]

    order = np.argsort(
        cleaned_time,
        kind="stable",
    )

    cleaned_uncertainty = (
        cleaned_uncertainty[order]
    )

    if not np.all(
        np.isfinite(cleaned_uncertainty)
    ):
        raise ValueError(
            "Uncertainty values associated with valid data "
            "must be finite."
        )

    if np.any(cleaned_uncertainty <= 0.0):
        raise ValueError(
            "Uncertainty values must be strictly positive."
        )

    return np.asarray(
        cleaned_uncertainty,
        dtype=float,
    )