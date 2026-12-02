import numpy as np
import pytest

from funfit.diagnostics import (
    chi_square,
    mean_squared_error,
    reduced_chi_square,
    residual_degrees_of_freedom,
    residual_standard_error,
    residual_sum_of_squares,
    residuals,
    root_mean_squared_error,
    standardized_residuals,
)


@pytest.fixture
def observed() -> np.ndarray:
    return np.array(
        [1.0, 2.0, 3.0, 4.0]
    )


@pytest.fixture
def predicted() -> np.ndarray:
    return np.array(
        [0.5, 2.5, 2.0, 4.0]
    )


def test_residuals_follow_observed_minus_predicted(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    result = residuals(
        observed,
        predicted,
    )

    expected = np.array(
        [0.5, -0.5, 1.0, 0.0]
    )

    assert np.allclose(result, expected)


def test_residual_sum_of_squares(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    result = residual_sum_of_squares(
        observed,
        predicted,
    )

    expected = (
        0.5**2
        + (-0.5) ** 2
        + 1.0**2
        + 0.0**2
    )

    assert np.isclose(result, expected)


def test_mean_squared_error(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    result = mean_squared_error(
        observed,
        predicted,
    )

    expected = 1.5 / 4.0

    assert np.isclose(result, expected)


def test_root_mean_squared_error(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    result = root_mean_squared_error(
        observed,
        predicted,
    )

    expected = np.sqrt(1.5 / 4.0)

    assert np.isclose(result, expected)


def test_perfect_prediction_has_zero_error() -> None:
    values = np.array(
        [1.0, 2.0, 3.0]
    )

    assert residual_sum_of_squares(
        values,
        values,
    ) == 0.0

    assert mean_squared_error(
        values,
        values,
    ) == 0.0

    assert root_mean_squared_error(
        values,
        values,
    ) == 0.0


def test_residual_degrees_of_freedom() -> None:
    result = residual_degrees_of_freedom(
        number_of_observations=100,
        number_of_free_parameters=4,
    )

    assert result == 96


def test_residual_standard_error(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    result = residual_standard_error(
        observed,
        predicted,
        number_of_free_parameters=1,
    )

    expected = np.sqrt(1.5 / 3.0)

    assert np.isclose(result, expected)


def test_standardized_residuals(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    uncertainty = np.array(
        [0.5, 0.5, 0.25, 1.0]
    )

    result = standardized_residuals(
        observed,
        predicted,
        uncertainty,
    )

    expected = np.array(
        [1.0, -1.0, 4.0, 0.0]
    )

    assert np.allclose(result, expected)


def test_chi_square(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    uncertainty = np.array(
        [0.5, 0.5, 0.25, 1.0]
    )

    result = chi_square(
        observed,
        predicted,
        uncertainty,
    )

    expected = (
        1.0**2
        + (-1.0) ** 2
        + 4.0**2
        + 0.0**2
    )

    assert np.isclose(result, expected)


def test_reduced_chi_square(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    uncertainty = np.array(
        [0.5, 0.5, 0.25, 1.0]
    )

    result = reduced_chi_square(
        observed,
        predicted,
        uncertainty,
        number_of_free_parameters=1,
    )

    expected = 18.0 / 3.0

    assert np.isclose(result, expected)


def test_list_inputs_are_supported() -> None:
    result = residuals(
        [1.0, 2.0],
        [0.5, 2.5],
    )

    assert np.allclose(
        result,
        [0.5, -0.5],
    )


def test_different_lengths_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        residuals(
            [1.0, 2.0, 3.0],
            [1.0, 2.0],
        )


def test_empty_arrays_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        residuals([], [])


def test_multidimensional_observed_values_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Observed values must be one-dimensional",
    ):
        residuals(
            [[1.0, 2.0]],
            [1.0, 2.0],
        )


def test_multidimensional_predicted_values_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Predicted values must be one-dimensional",
    ):
        residuals(
            [1.0, 2.0],
            [[1.0, 2.0]],
        )


def test_non_finite_observation_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Observed values must contain only finite",
    ):
        residuals(
            [1.0, np.nan, 3.0],
            [1.0, 2.0, 3.0],
        )


def test_non_finite_prediction_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Predicted values must contain only finite",
    ):
        residuals(
            [1.0, 2.0, 3.0],
            [1.0, np.inf, 3.0],
        )


def test_zero_uncertainty_is_rejected(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    uncertainty = np.array(
        [0.5, 0.0, 0.5, 0.5]
    )

    with pytest.raises(
        ValueError,
        match="strictly positive",
    ):
        standardized_residuals(
            observed,
            predicted,
            uncertainty,
        )


def test_negative_uncertainty_is_rejected(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    uncertainty = np.array(
        [0.5, -0.5, 0.5, 0.5]
    )

    with pytest.raises(
        ValueError,
        match="strictly positive",
    ):
        standardized_residuals(
            observed,
            predicted,
            uncertainty,
        )


def test_uncertainty_length_must_match(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        standardized_residuals(
            observed,
            predicted,
            [0.5, 0.5],
        )


def test_non_positive_degrees_of_freedom_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must be positive",
    ):
        residual_degrees_of_freedom(
            number_of_observations=4,
            number_of_free_parameters=4,
        )


def test_negative_free_parameter_count_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        residual_degrees_of_freedom(
            number_of_observations=10,
            number_of_free_parameters=-1,
        )


def test_boolean_observation_count_is_rejected() -> None:
    with pytest.raises(
        TypeError,
        match="must be an integer",
    ):
        residual_degrees_of_freedom(
            number_of_observations=True,
            number_of_free_parameters=1,
        )