import pytest

from funfit.parameters import Parameter, ParameterSpec


@pytest.fixture
def timescale_specification() -> ParameterSpec:
    return ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
        unit="s",
        description="Characteristic relaxation timescale.",
    )


@pytest.fixture
def timescale_parameter(
    timescale_specification: ParameterSpec,
) -> Parameter:
    return Parameter(
        specification=timescale_specification,
        value=10.0,
        lower=0.1,
        upper=1000.0,
    )


def test_parameter_uses_supplied_value(
    timescale_parameter: Parameter,
) -> None:
    assert timescale_parameter.value == 10.0


def test_parameter_stores_initial_value(
    timescale_parameter: Parameter,
) -> None:
    assert timescale_parameter.initial_value == 10.0


def test_parameter_uses_specification_default_when_value_is_absent(
    timescale_specification: ParameterSpec,
) -> None:
    parameter = Parameter(
        specification=timescale_specification
    )

    assert parameter.value == 1.0
    assert parameter.initial_value == 1.0


def test_parameter_uses_specification_bounds_by_default(
    timescale_specification: ParameterSpec,
) -> None:
    parameter = Parameter(
        specification=timescale_specification
    )

    assert parameter.lower == 0.0
    assert parameter.upper == float("inf")


def test_parameter_properties(
    timescale_parameter: Parameter,
) -> None:
    assert timescale_parameter.name == "timescale"
    assert timescale_parameter.symbol == "tau"
    assert timescale_parameter.unit == "s"
    assert (
        timescale_parameter.description
        == "Characteristic relaxation timescale."
    )


def test_parameter_is_free_by_default(
    timescale_parameter: Parameter,
) -> None:
    assert timescale_parameter.free
    assert not timescale_parameter.fixed


def test_set_value_changes_current_value(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_value(20.0)

    assert timescale_parameter.value == 20.0
    assert timescale_parameter.initial_value == 10.0


def test_set_value_can_update_initial_value(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_value(
        20.0,
        update_initial=True,
    )

    assert timescale_parameter.value == 20.0
    assert timescale_parameter.initial_value == 20.0


def test_value_below_fitting_bound_is_rejected(
    timescale_parameter: Parameter,
) -> None:
    with pytest.raises(
        ValueError,
        match="fitting lower bound",
    ):
        timescale_parameter.set_value(0.01)


def test_value_above_fitting_bound_is_rejected(
    timescale_parameter: Parameter,
) -> None:
    with pytest.raises(
        ValueError,
        match="fitting upper bound",
    ):
        timescale_parameter.set_value(2000.0)


def test_invalid_initial_value_is_rejected(
    timescale_specification: ParameterSpec,
) -> None:
    with pytest.raises(
        ValueError,
        match="below its fitting lower bound",
    ):
        Parameter(
            specification=timescale_specification,
            value=0.01,
            lower=0.1,
            upper=100.0,
        )


def test_set_bounds_changes_bounds(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_bounds(
        lower=1.0,
        upper=100.0,
    )

    assert timescale_parameter.lower == 1.0
    assert timescale_parameter.upper == 100.0


def test_set_bounds_rejects_inverted_bounds(
    timescale_parameter: Parameter,
) -> None:
    with pytest.raises(
        ValueError,
        match="Lower fitting bound must be smaller",
    ):
        timescale_parameter.set_bounds(
            lower=100.0,
            upper=1.0,
        )


def test_set_bounds_must_contain_current_value(
    timescale_parameter: Parameter,
) -> None:
    with pytest.raises(
        ValueError,
        match="below the proposed lower bound",
    ):
        timescale_parameter.set_bounds(
            lower=20.0,
            upper=100.0,
        )


def test_fitting_bound_cannot_violate_mathematical_domain(
    timescale_parameter: Parameter,
) -> None:
    with pytest.raises(
        ValueError,
        match="mathematical lower bound",
    ):
        timescale_parameter.set_bounds(
            lower=-1.0,
            upper=100.0,
        )


def test_fix_marks_parameter_as_fixed(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.fix()

    assert timescale_parameter.fixed
    assert not timescale_parameter.free


def test_fix_can_assign_new_value(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.fix(25.0)

    assert timescale_parameter.fixed
    assert timescale_parameter.value == 25.0
    assert timescale_parameter.initial_value == 25.0


def test_release_marks_parameter_as_free(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.fix()
    timescale_parameter.release()

    assert not timescale_parameter.fixed
    assert timescale_parameter.free


def test_standard_error_is_none_by_default(
    timescale_parameter: Parameter,
) -> None:
    assert timescale_parameter.stderr is None


def test_set_standard_error(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_standard_error(0.25)

    assert timescale_parameter.stderr == 0.25


def test_negative_standard_error_is_rejected(
    timescale_parameter: Parameter,
) -> None:
    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        timescale_parameter.set_standard_error(-0.25)


def test_standard_error_can_be_cleared(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_standard_error(0.25)
    timescale_parameter.set_standard_error(None)

    assert timescale_parameter.stderr is None


def test_reset_restores_initial_value(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_value(20.0)
    timescale_parameter.set_standard_error(0.25)

    timescale_parameter.reset()

    assert timescale_parameter.value == 10.0
    assert timescale_parameter.stderr is None


def test_copy_is_independent(
    timescale_parameter: Parameter,
) -> None:
    copied_parameter = timescale_parameter.copy()

    copied_parameter.set_value(20.0)

    assert copied_parameter.value == 20.0
    assert timescale_parameter.value == 10.0


def test_copy_preserves_parameter_state(
    timescale_parameter: Parameter,
) -> None:
    timescale_parameter.set_standard_error(0.25)

    copied_parameter = timescale_parameter.copy()

    assert copied_parameter.name == timescale_parameter.name
    assert copied_parameter.value == timescale_parameter.value
    assert (
        copied_parameter.initial_value
        == timescale_parameter.initial_value
    )
    assert copied_parameter.lower == timescale_parameter.lower
    assert copied_parameter.upper == timescale_parameter.upper
    assert copied_parameter.fixed == timescale_parameter.fixed
    assert copied_parameter.stderr == timescale_parameter.stderr


def test_invalid_specification_is_rejected() -> None:
    with pytest.raises(
        TypeError,
        match="ParameterSpec",
    ):
        Parameter(
            specification="timescale",  # type: ignore[arg-type]
            value=10.0,
        )


def test_fixed_must_be_boolean(
    timescale_specification: ParameterSpec,
) -> None:
    with pytest.raises(
        TypeError,
        match="fixed must be a Boolean",
    ):
        Parameter(
            specification=timescale_specification,
            value=10.0,
            fixed=1,  # type: ignore[arg-type]
        )