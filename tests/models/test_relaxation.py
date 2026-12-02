import numpy as np
import pytest

from funfit.models import (
    StretchedExponential,
    available_models,
    get_model,
    get_model_class,
    is_model_registered,
    iter_model_classes,
)
from funfit.models.relaxation import stretched_exponential


@pytest.fixture
def model() -> StretchedExponential:
    """Return a stretched-exponential model for testing."""
    return StretchedExponential()


@pytest.fixture
def parameters() -> dict[str, float]:
    """Return a valid parameter mapping for testing."""
    return {
        "amplitude": 2.5,
        "timescale": 10.0,
        "stretching": 0.8,
        "offset": 0.2,
    }


# ============================================================
# Tests for the plain mathematical function
# ============================================================


def test_function_value_at_zero() -> None:
    result = stretched_exponential(
        time=np.array([0.0]),
        amplitude=2.5,
        timescale=10.0,
        stretching=0.8,
        offset=0.2,
    )

    expected = 2.5 + 0.2

    assert np.isclose(result[0], expected)


def test_function_value_at_timescale() -> None:
    amplitude = 2.5
    timescale = 10.0
    offset = 0.2

    result = stretched_exponential(
        time=np.array([timescale]),
        amplitude=amplitude,
        timescale=timescale,
        stretching=0.8,
        offset=offset,
    )

    expected = amplitude / np.e + offset

    assert np.isclose(result[0], expected)


def test_function_beta_one_gives_ordinary_exponential() -> None:
    time = np.linspace(0.0, 20.0, 100)

    amplitude = 2.0
    timescale = 4.0
    offset = 0.3

    result = stretched_exponential(
        time=time,
        amplitude=amplitude,
        timescale=timescale,
        stretching=1.0,
        offset=offset,
    )

    expected = amplitude * np.exp(-time / timescale) + offset

    assert np.allclose(result, expected)


def test_function_long_time_limit_approaches_offset() -> None:
    result = stretched_exponential(
        time=np.array([1.0e12]),
        amplitude=2.5,
        timescale=10.0,
        stretching=0.8,
        offset=0.2,
    )

    assert np.isclose(result[0], 0.2)


def test_function_output_shape_matches_input_shape() -> None:
    time = np.logspace(-3, 3, 500)

    result = stretched_exponential(
        time=time,
        amplitude=1.5,
        timescale=10.0,
        stretching=0.75,
        offset=0.1,
    )

    assert result.shape == time.shape


def test_function_positive_amplitude_produces_decreasing_curve() -> None:
    time = np.linspace(0.0, 100.0, 1000)

    result = stretched_exponential(
        time=time,
        amplitude=2.0,
        timescale=10.0,
        stretching=0.8,
        offset=0.1,
    )

    assert np.all(np.diff(result) <= 0.0)


def test_function_negative_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative time"):
        stretched_exponential(
            time=np.array([-1.0, 0.0, 1.0]),
            amplitude=2.0,
            timescale=10.0,
            stretching=0.8,
            offset=0.1,
        )


def test_function_zero_timescale_is_rejected() -> None:
    with pytest.raises(ValueError, match="timescale"):
        stretched_exponential(
            time=np.array([1.0]),
            amplitude=2.0,
            timescale=0.0,
            stretching=0.8,
            offset=0.1,
        )


def test_function_negative_timescale_is_rejected() -> None:
    with pytest.raises(ValueError, match="timescale"):
        stretched_exponential(
            time=np.array([1.0]),
            amplitude=2.0,
            timescale=-10.0,
            stretching=0.8,
            offset=0.1,
        )


def test_function_zero_stretching_is_rejected() -> None:
    with pytest.raises(ValueError, match="stretching"):
        stretched_exponential(
            time=np.array([1.0]),
            amplitude=2.0,
            timescale=10.0,
            stretching=0.0,
            offset=0.1,
        )


def test_function_non_finite_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        stretched_exponential(
            time=np.array([0.0, np.nan, 1.0]),
            amplitude=2.0,
            timescale=10.0,
            stretching=0.8,
            offset=0.1,
        )


def test_function_empty_time_array_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        stretched_exponential(
            time=np.array([]),
            amplitude=2.0,
            timescale=10.0,
            stretching=0.8,
            offset=0.1,
        )


# ============================================================
# Tests for the StretchedExponential model object
# ============================================================


def test_model_metadata(model: StretchedExponential) -> None:
    assert model.name == "stretched_exponential"
    assert model.display_name == "Stretched exponential"
    assert model.category == "relaxation"


def test_model_parameter_names(model: StretchedExponential) -> None:
    assert model.parameter_names == (
        "amplitude",
        "timescale",
        "stretching",
        "offset",
    )


def test_model_number_of_parameters(
    model: StretchedExponential,
) -> None:
    assert model.number_of_parameters == 4


def test_model_default_parameters(
    model: StretchedExponential,
) -> None:
    assert model.default_parameters() == {
        "amplitude": 1.0,
        "timescale": 1.0,
        "stretching": 1.0,
        "offset": 0.0,
    }


def test_model_matches_plain_function(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    time = np.logspace(-3, 3, 500)

    model_result = model(time, **parameters)

    function_result = stretched_exponential(
        time=time,
        **parameters,
    )

    assert np.allclose(model_result, function_result)


def test_model_value_at_zero(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    expected = parameters["amplitude"] + parameters["offset"]

    result = model.value_at_zero(parameters)

    assert np.isclose(result, expected)


def test_model_value_at_timescale(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    expected = parameters["amplitude"] / np.e + parameters["offset"]

    result = model.value_at_timescale(parameters)

    assert np.isclose(result, expected)


def test_model_asymptote(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    result = model.asymptote(parameters)

    assert result == parameters["offset"]


def test_model_rejects_missing_parameter(
    model: StretchedExponential,
) -> None:
    with pytest.raises(ValueError, match="Missing parameters"):
        model(
            np.array([1.0]),
            amplitude=2.0,
            timescale=10.0,
            stretching=0.8,
        )


def test_model_rejects_unexpected_parameter(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    invalid_parameters = {
        **parameters,
        "unknown": 5.0,
    }

    with pytest.raises(ValueError, match="Unexpected parameters"):
        model(
            np.array([1.0]),
            **invalid_parameters,
        )


def test_model_rejects_two_dimensional_x(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    time = np.array(
        [
            [0.0, 1.0],
            [2.0, 3.0],
        ]
    )

    with pytest.raises(ValueError, match="one-dimensional"):
        model(time, **parameters)


def test_model_rejects_empty_x(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        model(np.array([]), **parameters)


def test_model_rejects_non_finite_x(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    time = np.array([0.0, np.inf, 2.0])

    with pytest.raises(ValueError, match="finite"):
        model(time, **parameters)


def test_model_parameter_vector(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    result = model.parameter_vector(parameters)

    expected = np.array(
        [
            2.5,
            10.0,
            0.8,
            0.2,
        ]
    )

    assert np.allclose(result, expected)


def test_model_parameter_mapping(
    model: StretchedExponential,
) -> None:
    result = model.parameter_mapping(
        [2.5, 10.0, 0.8, 0.2]
    )

    assert result == {
        "amplitude": 2.5,
        "timescale": 10.0,
        "stretching": 0.8,
        "offset": 0.2,
    }


def test_model_parameter_mapping_rejects_wrong_length(
    model: StretchedExponential,
) -> None:
    with pytest.raises(
        ValueError,
        match="expects 4 parameter values",
    ):
        model.parameter_mapping(
            [2.5, 10.0, 0.8]
        )


def test_model_scipy_function_matches_direct_evaluation(
    model: StretchedExponential,
    parameters: dict[str, float],
) -> None:
    time = np.logspace(-3, 3, 500)

    direct_result = model(
        time,
        **parameters,
    )

    scipy_function = model.scipy_function()

    positional_result = scipy_function(
        time,
        parameters["amplitude"],
        parameters["timescale"],
        parameters["stretching"],
        parameters["offset"],
    )

    assert np.allclose(direct_result, positional_result)


def test_model_scipy_function_rejects_wrong_parameter_count(
    model: StretchedExponential,
) -> None:
    scipy_function = model.scipy_function()

    with pytest.raises(
        ValueError,
        match="expects 4 parameter values",
    ):
        scipy_function(
            np.array([0.0, 1.0]),
            2.5,
            10.0,
            0.8,
        )

# ============================================================
# Tests for model registration and discovery
# ============================================================


def test_stretched_exponential_is_registered() -> None:
    assert is_model_registered(
        "stretched_exponential"
    )


def test_registered_model_appears_in_available_models() -> None:
    assert (
        "stretched_exponential"
        in available_models()
    )


def test_get_model_returns_new_model_instance() -> None:
    model = get_model(
        "stretched_exponential"
    )

    assert isinstance(
        model,
        StretchedExponential,
    )


def test_get_model_returns_new_instance_each_time() -> None:
    first_model = get_model(
        "stretched_exponential"
    )

    second_model = get_model(
        "stretched_exponential"
    )

    assert first_model is not second_model


def test_get_model_class_returns_model_class() -> None:
    model_class = get_model_class(
        "stretched_exponential"
    )

    assert model_class is StretchedExponential


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(
        KeyError,
        match="Unknown model",
    ):
        get_model(
            "model_that_does_not_exist"
        )


def test_iter_model_classes_contains_stretched_exponential() -> None:
    model_classes = tuple(
        iter_model_classes()
    )

    assert StretchedExponential in model_classes


def test_available_models_are_sorted() -> None:
    names = available_models()

    assert names == tuple(sorted(names))