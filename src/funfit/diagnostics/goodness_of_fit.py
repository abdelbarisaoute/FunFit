from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def prepare_observed_and_predicted(
    observed: ArrayLike,
    predicted: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """
    Convert and validate observed and predicted values.

    Parameters
    ----------
    observed:
        Experimental observations.

    predicted:
        Corresponding model predictions.

    Returns
    -------
    tuple
        Validated one-dimensional floating-point arrays.

    Raises
    ------
    TypeError
        If the inputs cannot be converted to numerical arrays.

    ValueError
        If the arrays are empty, multidimensional, unequal in length,
        or contain non-finite values.
    """
    try:
        observed_array = np.asarray(
            observed,
            dtype=float,
        )

        predicted_array = np.asarray(
            predicted,
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Observed and predicted values must be numerical."
        ) from error

    if observed_array.ndim != 1:
        raise ValueError(
            "Observed values must be one-dimensional."
        )

    if predicted_array.ndim != 1:
        raise ValueError(
            "Predicted values must be one-dimensional."
        )

    if observed_array.size == 0:
        raise ValueError(
            "Observed and predicted values cannot be empty."
        )

    if observed_array.size != predicted_array.size:
        raise ValueError(
            "Observed and predicted values must have the same length."
        )

    if not np.all(np.isfinite(observed_array)):
        raise ValueError(
            "Observed values must contain only finite values."
        )

    if not np.all(np.isfinite(predicted_array)):
        raise ValueError(
            "Predicted values must contain only finite values."
        )

    return observed_array, predicted_array


def residuals(
    observed: ArrayLike,
    predicted: ArrayLike,
) -> FloatArray:
    """
    Calculate raw residuals.

    Residuals follow the convention

        residual = observed - predicted.
    """
    observed_array, predicted_array = (
        prepare_observed_and_predicted(
            observed,
            predicted,
        )
    )

    return np.asarray(
        observed_array - predicted_array,
        dtype=float,
    )


def residual_sum_of_squares(
    observed: ArrayLike,
    predicted: ArrayLike,
) -> float:
    """
    Calculate the residual sum of squares.

    RSS is defined as

        RSS = sum((observed - predicted)**2).
    """
    raw_residuals = residuals(
        observed,
        predicted,
    )

    return float(
        np.sum(raw_residuals**2)
    )


def mean_squared_error(
    observed: ArrayLike,
    predicted: ArrayLike,
) -> float:
    """
    Calculate the mean squared error.

    MSE is defined as

        MSE = RSS / n,

    where n is the number of observations.
    """
    raw_residuals = residuals(
        observed,
        predicted,
    )

    return float(
        np.mean(raw_residuals**2)
    )


def root_mean_squared_error(
    observed: ArrayLike,
    predicted: ArrayLike,
) -> float:
    """
    Calculate the root mean squared error.

    RMSE is defined as

        RMSE = sqrt(RSS / n).
    """
    return float(
        np.sqrt(
            mean_squared_error(
                observed,
                predicted,
            )
        )
    )


def residual_degrees_of_freedom(
    number_of_observations: int,
    number_of_free_parameters: int,
) -> int:
    """
    Calculate residual degrees of freedom.

    The residual degrees of freedom are

        dof = n - k,

    where n is the number of observations and k is the number of free
    fitted parameters.
    """
    if isinstance(number_of_observations, bool):
        raise TypeError(
            "number_of_observations must be an integer."
        )

    if isinstance(number_of_free_parameters, bool):
        raise TypeError(
            "number_of_free_parameters must be an integer."
        )

    if not isinstance(number_of_observations, int):
        raise TypeError(
            "number_of_observations must be an integer."
        )

    if not isinstance(number_of_free_parameters, int):
        raise TypeError(
            "number_of_free_parameters must be an integer."
        )

    if number_of_observations <= 0:
        raise ValueError(
            "number_of_observations must be positive."
        )

    if number_of_free_parameters < 0:
        raise ValueError(
            "number_of_free_parameters cannot be negative."
        )

    degrees_of_freedom = (
        number_of_observations
        - number_of_free_parameters
    )

    if degrees_of_freedom <= 0:
        raise ValueError(
            "Residual degrees of freedom must be positive. "
            "The number of observations must exceed the number "
            "of free parameters."
        )

    return degrees_of_freedom


def residual_standard_error(
    observed: ArrayLike,
    predicted: ArrayLike,
    *,
    number_of_free_parameters: int,
) -> float:
    """
    Estimate residual standard deviation.

    The residual standard error is

        sqrt(RSS / (n - k)),

    where k is the number of free fitted parameters.

    Unlike RMSE, this quantity accounts for parameters estimated from
    the data.
    """
    observed_array, predicted_array = (
        prepare_observed_and_predicted(
            observed,
            predicted,
        )
    )

    degrees_of_freedom = residual_degrees_of_freedom(
        number_of_observations=observed_array.size,
        number_of_free_parameters=number_of_free_parameters,
    )

    rss = residual_sum_of_squares(
        observed_array,
        predicted_array,
    )

    return float(
        np.sqrt(rss / degrees_of_freedom)
    )


def standardized_residuals(
    observed: ArrayLike,
    predicted: ArrayLike,
    uncertainty: ArrayLike,
) -> FloatArray:
    """
    Calculate residuals divided by observational uncertainties.

    Standardized residuals are

        (observed - predicted) / uncertainty.

    Every uncertainty value must be finite and strictly positive.
    """
    raw_residuals = residuals(
        observed,
        predicted,
    )

    try:
        uncertainty_array = np.asarray(
            uncertainty,
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Uncertainty values must be numerical."
        ) from error

    if uncertainty_array.ndim != 1:
        raise ValueError(
            "Uncertainty values must be one-dimensional."
        )

    if uncertainty_array.size != raw_residuals.size:
        raise ValueError(
            "Uncertainty values must have the same length as "
            "the observations."
        )

    if not np.all(np.isfinite(uncertainty_array)):
        raise ValueError(
            "Uncertainty values must be finite."
        )

    if np.any(uncertainty_array <= 0.0):
        raise ValueError(
            "Uncertainty values must be strictly positive."
        )

    return np.asarray(
        raw_residuals / uncertainty_array,
        dtype=float,
    )


def chi_square(
    observed: ArrayLike,
    predicted: ArrayLike,
    uncertainty: ArrayLike,
) -> float:
    """
    Calculate chi-square using supplied observational uncertainties.

    Chi-square is

        chi_square = sum(
            ((observed - predicted) / uncertainty)**2
        ).
    """
    standardized = standardized_residuals(
        observed,
        predicted,
        uncertainty,
    )

    return float(
        np.sum(standardized**2)
    )


def reduced_chi_square(
    observed: ArrayLike,
    predicted: ArrayLike,
    uncertainty: ArrayLike,
    *,
    number_of_free_parameters: int,
) -> float:
    """
    Calculate reduced chi-square.

    Reduced chi-square is

        chi_square / (n - k).
    """
    observed_array, predicted_array = (
        prepare_observed_and_predicted(
            observed,
            predicted,
        )
    )

    degrees_of_freedom = residual_degrees_of_freedom(
        number_of_observations=observed_array.size,
        number_of_free_parameters=number_of_free_parameters,
    )

    value = chi_square(
        observed_array,
        predicted_array,
        uncertainty,
    )

    return float(
        value / degrees_of_freedom
    )