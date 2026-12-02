import pytest

from funfit.parameters import ParameterSpec


def test_valid_parameter_specification() -> None:
    specification = ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
        upper=100.0,
        unit="s",
        description="Characteristic relaxation timescale.",
    )

    assert specification.name == "timescale"
    assert specification.symbol == "tau"
    assert specification.default == 1.0
    assert specification.lower == 0.0
    assert specification.upper == 100.0
    assert specification.unit == "s"
    assert (
        specification.description
        == "Characteristic relaxation timescale."
    )


def test_default_unbounded_parameter() -> None:
    specification = ParameterSpec(
        name="offset",
        symbol="c",
        default=0.0,
    )

    assert specification.lower == float("-inf")
    assert specification.upper == float("inf")


def test_valid_integer_is_converted_to_float() -> None:
    specification = ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
    )

    result = specification.validate(4)

    assert result == 4.0
    assert isinstance(result, float)


def test_empty_name_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        ParameterSpec(
            name="",
            symbol="A",
            default=1.0,
        )


def test_non_string_name_is_rejected() -> None:
    with pytest.raises(
        TypeError,
        match="name must be a string",
    ):
        ParameterSpec(
            name=42,  # type: ignore[arg-type]
            symbol="A",
            default=1.0,
        )


def test_invalid_python_identifier_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="valid Python identifier",
    ):
        ParameterSpec(
            name="relaxation time",
            symbol="tau",
            default=1.0,
        )


def test_name_starting_with_number_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="valid Python identifier",
    ):
        ParameterSpec(
            name="1timescale",
            symbol="tau",
            default=1.0,
        )


def test_empty_symbol_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must have a symbol",
    ):
        ParameterSpec(
            name="timescale",
            symbol="",
            default=1.0,
        )


def test_non_string_symbol_is_rejected() -> None:
    with pytest.raises(
        TypeError,
        match="must be a string",
    ):
        ParameterSpec(
            name="timescale",
            symbol=4,  # type: ignore[arg-type]
            default=1.0,
        )


def test_inverted_bounds_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Lower bound must be smaller",
    ):
        ParameterSpec(
            name="timescale",
            symbol="tau",
            default=5.0,
            lower=10.0,
            upper=1.0,
        )


def test_equal_bounds_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Lower bound must be smaller",
    ):
        ParameterSpec(
            name="fraction",
            symbol="f",
            default=0.5,
            lower=1.0,
            upper=1.0,
        )


def test_default_below_lower_bound_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="greater than or equal",
    ):
        ParameterSpec(
            name="timescale",
            symbol="tau",
            default=-1.0,
            lower=0.0,
        )


def test_default_above_upper_bound_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="less than or equal",
    ):
        ParameterSpec(
            name="fraction",
            symbol="f",
            default=1.5,
            lower=0.0,
            upper=1.0,
        )


def test_non_finite_default_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        ParameterSpec(
            name="timescale",
            symbol="tau",
            default=float("nan"),
        )


def test_value_below_lower_bound_is_rejected() -> None:
    specification = ParameterSpec(
        name="fraction",
        symbol="f",
        default=0.5,
        lower=0.0,
        upper=1.0,
    )

    with pytest.raises(
        ValueError,
        match="greater than or equal",
    ):
        specification.validate(-0.1)


def test_value_above_upper_bound_is_rejected() -> None:
    specification = ParameterSpec(
        name="fraction",
        symbol="f",
        default=0.5,
        lower=0.0,
        upper=1.0,
    )

    with pytest.raises(
        ValueError,
        match="less than or equal",
    ):
        specification.validate(1.1)


def test_lower_bound_is_inclusive() -> None:
    specification = ParameterSpec(
        name="fraction",
        symbol="f",
        default=0.5,
        lower=0.0,
        upper=1.0,
    )

    assert specification.validate(0.0) == 0.0


def test_upper_bound_is_inclusive() -> None:
    specification = ParameterSpec(
        name="fraction",
        symbol="f",
        default=0.5,
        lower=0.0,
        upper=1.0,
    )

    assert specification.validate(1.0) == 1.0


def test_non_numeric_value_is_rejected() -> None:
    specification = ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
    )

    with pytest.raises(
        TypeError,
        match="requires a numerical value",
    ):
        specification.validate("not-a-number")


def test_boolean_value_is_rejected() -> None:
    specification = ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
    )

    with pytest.raises(
        TypeError,
        match="Boolean",
    ):
        specification.validate(True)


def test_contains_returns_true_for_valid_value() -> None:
    specification = ParameterSpec(
        name="fraction",
        symbol="f",
        default=0.5,
        lower=0.0,
        upper=1.0,
    )

    assert specification.contains(0.75)


def test_contains_returns_false_for_invalid_value() -> None:
    specification = ParameterSpec(
        name="fraction",
        symbol="f",
        default=0.5,
        lower=0.0,
        upper=1.0,
    )

    assert not specification.contains(1.5)


def test_specification_is_immutable() -> None:
    specification = ParameterSpec(
        name="timescale",
        symbol="tau",
        default=1.0,
        lower=0.0,
    )

    with pytest.raises(AttributeError):
        specification.default = 5.0  # type: ignore[misc]