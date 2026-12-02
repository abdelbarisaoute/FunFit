from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """
    Scientific definition of a model parameter.

    A ParameterSpec describes the identity, default value, mathematical
    domain, unit, and scientific meaning of a parameter.

    It does not contain a fitted value or an uncertainty. Those belong to
    a future Parameter class representing one particular fitting problem.

    Parameters
    ----------
    name:
        Machine-readable parameter name. It must be a valid Python
        identifier, such as ``timescale`` or ``peak_width``.

    symbol:
        Mathematical symbol used in equations and reports.

    default:
        Default numerical value.

    lower:
        Inclusive mathematical lower bound.

    upper:
        Inclusive mathematical upper bound.

    unit:
        Optional description of the physical unit.

    description:
        Scientific explanation of the parameter.
    """

    name: str
    symbol: str
    default: float
    lower: float = float("-inf")
    upper: float = float("inf")
    unit: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        """
        Validate the complete specification after construction.
        """
        if not isinstance(self.name, str):
            raise TypeError("Parameter name must be a string.")

        if not self.name:
            raise ValueError("Parameter name cannot be empty.")

        if not self.name.isidentifier():
            raise ValueError(
                f"Parameter name {self.name!r} is not a valid "
                "Python identifier."
            )

        if not isinstance(self.symbol, str):
            raise TypeError(
                f"Symbol for parameter {self.name!r} must be a string."
            )

        if not self.symbol:
            raise ValueError(
                f"Parameter {self.name!r} must have a symbol."
            )

        if self.lower >= self.upper:
            raise ValueError(
                f"Lower bound must be smaller than upper bound for "
                f"parameter {self.name!r}; received lower={self.lower} "
                f"and upper={self.upper}."
            )

        self.validate(self.default)

    def validate(self, value: float) -> float:
        """
        Validate and return a numerical parameter value.

        Parameters
        ----------
        value:
            Candidate parameter value.

        Returns
        -------
        float
            The validated value converted to a Python float.

        Raises
        ------
        TypeError
            If the value cannot be interpreted as a real number.

        ValueError
            If the value is non-finite or violates the parameter bounds.
        """
        if isinstance(value, bool):
            raise TypeError(
                f"Parameter {self.name!r} requires a numerical value, "
                "not a Boolean value."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"Parameter {self.name!r} requires a numerical value; "
                f"received {value!r}."
            ) from error

        if not isfinite(numeric_value):
            raise ValueError(
                f"Parameter {self.name!r} must be finite; "
                f"received {numeric_value}."
            )

        if numeric_value < self.lower:
            raise ValueError(
                f"Parameter {self.name!r} must be greater than or "
                f"equal to {self.lower}; received {numeric_value}."
            )

        if numeric_value > self.upper:
            raise ValueError(
                f"Parameter {self.name!r} must be less than or equal "
                f"to {self.upper}; received {numeric_value}."
            )

        return numeric_value

    def contains(self, value: object) -> bool:
        """
        Return whether a candidate value satisfies this specification.
        """
        try:
            self.validate(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

        return True
