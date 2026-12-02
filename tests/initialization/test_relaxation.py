import pytest

from funfit.initialization import InitializationResult
from funfit.models import StretchedExponential
from funfit.parameters import ParameterSet


@pytest.fixture
def initialization_result() -> InitializationResult:
    return InitializationResult(
        values={
            "amplitude": 2.5,
            "timescale": 10.0,
            "stretching": 0.8,
            "offset": 0.2,
        },
        lower_bounds={
            "amplitude": -10.0,
            "timescale": 0.1,
            "stretching": 0.05,
            "offset": -10.0,
        },
        upper_bounds={
            "amplitude": 10.0,
            "timescale": 1000.0,
            "stretching": 2.0,
            "offset": 10.0,
        },
        method="test_initializer",
        success=True,
        diagnostics={
            "number_of_points": 100,
        },
    )


def test_initialization_result_values(
    initialization_result: InitializationResult,
) -> None:
    assert initialization_result.values == {
        "amplitude": 2.5,
        "timescale": 10.0,
        "stretching": 0.8,
        "offset": 0.2,
    }


def test_initialization_result_parameter_names(
    initialization_result: InitializationResult,
) -> None:
    assert initialization_result.parameter_names == (
        "amplitude",
        "timescale",
        "stretching",
        "offset",
    )


def test_initialization_result_number_of_parameters(
    initialization_result: InitializationResult,
) -> None:
    assert initialization_result.number_of_parameters == 4


def test_initialization_result_value_lookup(
    initialization_result: InitializationResult,
) -> None:
    assert (
        initialization_result.value("timescale")
        == 10.0
    )


def test_initialization_result_bounds_lookup(
    initialization_result: InitializationResult,
) -> None:
    assert initialization_result.bounds(
        "timescale"
    ) == (0.1, 1000.0)


def test_initialization_result_has_no_warnings(
    initialization_result: InitializationResult,
) -> None:
    assert not initialization_result.has_warnings


def test_initialization_result_with_warning() -> None:
    result = InitializationResult(
        values={"timescale": 10.0},
        lower_bounds={"timescale": 0.1},
        upper_bounds={"timescale": 1000.0},
        method="fallback",
        warnings=[
            "The primary initializer failed.",
        ],
    )

    assert result.has_warnings

    assert result.warnings == (
        "The primary initializer failed.",
    )


def test_initialization_result_creates_parameter_set(
    initialization_result: InitializationResult,
) -> None:
    model = StretchedExponential()

    parameters = initialization_result.create_parameter_set(
        model
    )

    assert isinstance(parameters, ParameterSet)

    assert parameters.to_mapping() == {
        "amplitude": 2.5,
        "timescale": 10.0,
        "stretching": 0.8,
        "offset": 0.2,
    }


def test_created_parameter_set_has_initialization_bounds(
    initialization_result: InitializationResult,
) -> None:
    model = StretchedExponential()

    parameters = initialization_result.create_parameter_set(
        model
    )

    assert parameters["timescale"].lower == 0.1
    assert parameters["timescale"].upper == 1000.0

    assert parameters["stretching"].lower == 0.05
    assert parameters["stretching"].upper == 2.0


def test_create_parameter_set_rejects_missing_parameter() -> None:
    result = InitializationResult(
        values={
            "amplitude": 2.5,
            "timescale": 10.0,
            "stretching": 0.8,
        },
        lower_bounds={
            "amplitude": -10.0,
            "timescale": 0.1,
            "stretching": 0.05,
        },
        upper_bounds={
            "amplitude": 10.0,
            "timescale": 1000.0,
            "stretching": 2.0,
        },
        method="incomplete_initializer",
    )

    with pytest.raises(
        ValueError,
        match="missing parameters",
    ):
        result.create_parameter_set(
            StretchedExponential()
        )


def test_empty_values_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        InitializationResult(
            values={},
            lower_bounds={},
            upper_bounds={},
            method="empty",
        )


def test_empty_method_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        InitializationResult(
            values={"timescale": 10.0},
            lower_bounds={"timescale": 0.1},
            upper_bounds={"timescale": 1000.0},
            method="",
        )


def test_non_finite_initial_value_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        InitializationResult(
            values={
                "timescale": float("nan"),
            },
            lower_bounds={
                "timescale": 0.1,
            },
            upper_bounds={
                "timescale": 1000.0,
            },
            method="invalid",
        )


def test_infinite_bounds_are_allowed() -> None:
    result = InitializationResult(
        values={"offset": 0.0},
        lower_bounds={
            "offset": float("-inf"),
        },
        upper_bounds={
            "offset": float("inf"),
        },
        method="unbounded",
    )

    assert result.bounds("offset") == (
        float("-inf"),
        float("inf"),
    )


def test_mismatched_lower_bound_names_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="lower_bounds parameter names",
    ):
        InitializationResult(
            values={
                "timescale": 10.0,
            },
            lower_bounds={
                "wrong_name": 0.1,
            },
            upper_bounds={
                "timescale": 1000.0,
            },
            method="invalid",
        )


def test_mismatched_upper_bound_names_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="upper_bounds parameter names",
    ):
        InitializationResult(
            values={
                "timescale": 10.0,
            },
            lower_bounds={
                "timescale": 0.1,
            },
            upper_bounds={
                "wrong_name": 1000.0,
            },
            method="invalid",
        )


def test_inverted_bounds_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Lower bound must be smaller",
    ):
        InitializationResult(
            values={"timescale": 10.0},
            lower_bounds={"timescale": 100.0},
            upper_bounds={"timescale": 1.0},
            method="invalid",
        )


def test_initial_value_below_bound_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="below its lower bound",
    ):
        InitializationResult(
            values={"timescale": 0.01},
            lower_bounds={"timescale": 0.1},
            upper_bounds={"timescale": 1000.0},
            method="invalid",
        )


def test_initial_value_above_bound_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="above its upper bound",
    ):
        InitializationResult(
            values={"timescale": 2000.0},
            lower_bounds={"timescale": 0.1},
            upper_bounds={"timescale": 1000.0},
            method="invalid",
        )


def test_unknown_value_lookup_is_rejected(
    initialization_result: InitializationResult,
) -> None:
    with pytest.raises(
        KeyError,
        match="Unknown initialized parameter",
    ):
        initialization_result.value("unknown")


def test_copy_is_independent(
    initialization_result: InitializationResult,
) -> None:
    copied_result = initialization_result.copy()

    copied_result.values["timescale"] = 20.0
    copied_result.diagnostics["number_of_points"] = 200

    assert (
        initialization_result.values["timescale"]
        == 10.0
    )

    assert (
        initialization_result.diagnostics[
            "number_of_points"
        ]
        == 100
    )