import numpy as np
import pytest

from funfit.models import StretchedExponential
from funfit.parameters import (
    Parameter,
    ParameterSet,
    ParameterSpec,
)


@pytest.fixture
def model() -> StretchedExponential:
    return StretchedExponential()


@pytest.fixture
def parameter_set(
    model: StretchedExponential,
) -> ParameterSet:
    parameters = ParameterSet.from_model(model)

    parameters.update_values(
        {
            "amplitude": 2.5,
            "timescale": 10.0,
            "stretching": 0.8,
            "offset": 0.2,
        },
        update_initial=True,
    )

    parameters.set_bounds(
        {
            "amplitude": (-10.0, 10.0),
            "timescale": (0.1, 1000.0),
            "stretching": (0.05, 2.0),
            "offset": (-10.0, 10.0),
        }
    )

    return parameters


def test_parameter_set_from_model(
    model: StretchedExponential,
) -> None:
    parameters = ParameterSet.from_model(model)

    assert parameters.names == (
        "amplitude",
        "timescale",
        "stretching",
        "offset",
    )


def test_parameter_set_contains_model_defaults(
    model: StretchedExponential,
) -> None:
    parameters = ParameterSet.from_model(model)

    assert parameters.to_mapping() == {
        "amplitude": 1.0,
        "timescale": 1.0,
        "stretching": 1.0,
        "offset": 0.0,
    }


def test_parameter_access_by_name(
    parameter_set: ParameterSet,
) -> None:
    assert parameter_set["timescale"].value == 10.0


def test_unknown_parameter_is_rejected(
    parameter_set: ParameterSet,
) -> None:
    with pytest.raises(KeyError, match="Unknown parameter"):
        parameter_set["unknown"]


def test_parameter_set_length(
    parameter_set: ParameterSet,
) -> None:
    assert len(parameter_set) == 4
    assert parameter_set.number_of_parameters == 4


def test_parameter_iteration_preserves_order(
    parameter_set: ParameterSet,
) -> None:
    names = tuple(
        parameter.name
        for parameter in parameter_set
    )

    assert names == (
        "amplitude",
        "timescale",
        "stretching",
        "offset",
    )


def test_all_parameters_are_free_initially(
    parameter_set: ParameterSet,
) -> None:
    assert parameter_set.free_names == (
        "amplitude",
        "timescale",
        "stretching",
        "offset",
    )

    assert parameter_set.fixed_names == ()
    assert parameter_set.number_of_free_parameters == 4
    assert parameter_set.number_of_fixed_parameters == 0


def test_free_values(
    parameter_set: ParameterSet,
) -> None:
    expected = np.array(
        [2.5, 10.0, 0.8, 0.2]
    )

    assert np.allclose(
        parameter_set.free_values(),
        expected,
    )


def test_free_bounds(
    parameter_set: ParameterSet,
) -> None:
    lower, upper = parameter_set.free_bounds()

    expected_lower = np.array(
        [-10.0, 0.1, 0.05, -10.0]
    )

    expected_upper = np.array(
        [10.0, 1000.0, 2.0, 10.0]
    )

    assert np.allclose(lower, expected_lower)
    assert np.allclose(upper, expected_upper)


def test_fix_excludes_parameter_from_free_values(
    parameter_set: ParameterSet,
) -> None:
    parameter_set.fix(
        "offset",
        value=0.2,
    )

    assert parameter_set.fixed_names == ("offset",)

    assert parameter_set.free_names == (
        "amplitude",
        "timescale",
        "stretching",
    )

    expected = np.array(
        [2.5, 10.0, 0.8]
    )

    assert np.allclose(
        parameter_set.free_values(),
        expected,
    )


def test_release_restores_parameter_to_free_set(
    parameter_set: ParameterSet,
) -> None:
    parameter_set.fix("offset")
    parameter_set.release("offset")

    assert "offset" in parameter_set.free_names
    assert parameter_set.fixed_names == ()


def test_update_named_values(
    parameter_set: ParameterSet,
) -> None:
    parameter_set.update_values(
        {
            "amplitude": 3.0,
            "timescale": 20.0,
        }
    )

    assert parameter_set["amplitude"].value == 3.0
    assert parameter_set["timescale"].value == 20.0
    assert parameter_set["stretching"].value == 0.8
    assert parameter_set["offset"].value == 0.2


def test_update_named_values_rejects_unknown_parameter(
    parameter_set: ParameterSet,
) -> None:
    with pytest.raises(
        KeyError,
        match="Unknown parameters",
    ):
        parameter_set.update_values(
            {"unknown": 5.0}
        )


def test_update_named_values_is_atomic(
    parameter_set: ParameterSet,
) -> None:
    original_values = parameter_set.to_mapping()

    with pytest.raises(ValueError):
        parameter_set.update_values(
            {
                "amplitude": 3.0,
                "stretching": 4.0,
            }
        )

    assert parameter_set.to_mapping() == original_values


def test_update_from_free_values(
    parameter_set: ParameterSet,
) -> None:
    parameter_set.fix("offset")

    parameter_set.update_from_free_values(
        [3.0, 20.0, 1.1]
    )

    assert parameter_set.to_mapping() == {
        "amplitude": 3.0,
        "timescale": 20.0,
        "stretching": 1.1,
        "offset": 0.2,
    }


def test_update_from_free_values_rejects_wrong_length(
    parameter_set: ParameterSet,
) -> None:
    with pytest.raises(
        ValueError,
        match="Expected 4 free parameter values",
    ):
        parameter_set.update_from_free_values(
            [3.0, 20.0, 1.1]
        )


def test_set_bounds(
    parameter_set: ParameterSet,
) -> None:
    parameter_set.set_bounds(
        {
            "timescale": (1.0, 100.0),
            "stretching": (0.1, 1.5),
        }
    )

    assert parameter_set["timescale"].lower == 1.0
    assert parameter_set["timescale"].upper == 100.0

    assert parameter_set["stretching"].lower == 0.1
    assert parameter_set["stretching"].upper == 1.5


def test_set_bounds_is_atomic(
    parameter_set: ParameterSet,
) -> None:
    original_lower = parameter_set.lower_bounds_mapping()
    original_upper = parameter_set.upper_bounds_mapping()

    with pytest.raises(ValueError):
        parameter_set.set_bounds(
            {
                "amplitude": (-5.0, 5.0),
                "timescale": (20.0, 100.0),
            }
        )

    assert (
        parameter_set.lower_bounds_mapping()
        == original_lower
    )

    assert (
        parameter_set.upper_bounds_mapping()
        == original_upper
    )


def test_reset_restores_initial_values(
    parameter_set: ParameterSet,
) -> None:
    parameter_set.update_values(
        {
            "amplitude": 3.0,
            "timescale": 20.0,
        }
    )

    parameter_set["amplitude"].set_standard_error(0.1)

    parameter_set.reset()

    assert parameter_set.to_mapping() == {
        "amplitude": 2.5,
        "timescale": 10.0,
        "stretching": 0.8,
        "offset": 0.2,
    }

    assert parameter_set["amplitude"].stderr is None


def test_copy_is_independent(
    parameter_set: ParameterSet,
) -> None:
    copied_parameters = parameter_set.copy()

    copied_parameters.update_values(
        {"timescale": 20.0}
    )

    assert copied_parameters["timescale"].value == 20.0
    assert parameter_set["timescale"].value == 10.0


def test_duplicate_parameter_name_is_rejected() -> None:
    specification = ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
    )

    first = Parameter(specification=specification)
    second = Parameter(specification=specification)

    with pytest.raises(
        ValueError,
        match="already exists",
    ):
        ParameterSet([first, second])


def test_empty_parameter_set_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="at least one parameter",
    ):
        ParameterSet([])


def test_non_parameter_object_is_rejected() -> None:
    with pytest.raises(
        TypeError,
        match="Only Parameter objects",
    ):
        ParameterSet(
            ["not-a-parameter"]  # type: ignore[list-item]
        )


def test_parameter_set_representation(
    parameter_set: ParameterSet,
) -> None:
    representation = repr(parameter_set)

    assert "ParameterSet" in representation
    assert "amplitude=2.5" in representation
    assert "timescale=10.0" in representation