from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from funfit.parameters.specification import ParameterSpec


@dataclass(slots=True)
class Parameter:
    """
    State of one model parameter in a particular fitting problem.

    Parameters
    ----------
    specification:
        Immutable scientific definition of the parameter.

    value:
        Current value of the parameter. If omitted, the default value
        from the specification is used.

    lower:
        Inclusive lower fitting bound. If omitted, the mathematical
        lower bound from the specification is used.

    upper:
        Inclusive upper fitting bound. If omitted, the mathematical
        upper bound from the specification is used.

    fixed:
        If True, the optimizer must not vary this parameter.

    stderr:
        Estimated standard error after fitting. It is normally None
        before fitting.
    """

    specification: ParameterSpec
    value: float | None = None
    lower: float | None = None
    upper: float | None = None
    fixed: bool = False
    stderr: float | None = None
    initial_value: float = field(init=False)


    def __post_init__(self) -> None:
        """
        Validate and normalize the parameter state.
        """
        if not isinstance(self.specification, ParameterSpec):
            raise TypeError(
                "specification must be a ParameterSpec instance."
            )

        if not isinstance(self.fixed, bool):
            raise TypeError("fixed must be a Boolean value.")

        if self.value is None:
            self.value = self.specification.default
        else:
            self.value = self.specification.validate(self.value)

        if self.lower is None:
            self.lower = self.specification.lower
        else:
            self.lower = self._validate_bound(
                self.lower,
                bound_name="lower",
            )

        if self.upper is None:
            self.upper = self.specification.upper
        else:
            self.upper = self._validate_bound(
                self.upper,
                bound_name="upper",
            )

        self._validate_bound_order()
        self._validate_value_within_fitting_bounds()

        self.initial_value = self.value

        if self.stderr is not None:
            self.stderr = self._validate_standard_error(
                self.stderr
            )

    @property
    def name(self) -> str:
        """
        Return the parameter's machine-readable name.
        """
        return self.specification.name

    @property
    def symbol(self) -> str:
        """
        Return the parameter's mathematical symbol.
        """
        return self.specification.symbol

    @property
    def unit(self) -> str | None:
        """
        Return the parameter's unit description.
        """
        return self.specification.unit

    @property
    def description(self) -> str:
        """
        Return the parameter's scientific description.
        """
        return self.specification.description

    @property
    def free(self) -> bool:
        """
        Return whether the optimizer may vary this parameter.
        """
        return not self.fixed

    def set_value(
        self,
        value: float,
        *,
        update_initial: bool = False,
    ) -> None:
        """
        Assign a new parameter value.

        Parameters
        ----------
        value:
            New numerical value.

        update_initial:
            If True, also replace the stored initial value.

        Raises
        ------
        ValueError
            If the value violates the mathematical domain or the current
            fitting bounds.
        """
        validated_value = self.specification.validate(value)

        if validated_value < self.lower:
            raise ValueError(
                f"Value for parameter {self.name!r} must be greater "
                f"than or equal to its fitting lower bound "
                f"{self.lower}; received {validated_value}."
            )

        if validated_value > self.upper:
            raise ValueError(
                f"Value for parameter {self.name!r} must be less "
                f"than or equal to its fitting upper bound "
                f"{self.upper}; received {validated_value}."
            )

        self.value = validated_value

        if update_initial:
            self.initial_value = validated_value

    def set_bounds(
        self,
        lower: float,
        upper: float,
    ) -> None:
        """
        Replace the fitting bounds.

        The new bounds must remain inside the mathematical domain of the
        parameter and must contain the current parameter value.
        """
        validated_lower = self._validate_bound(
            lower,
            bound_name="lower",
        )

        validated_upper = self._validate_bound(
            upper,
            bound_name="upper",
        )

        if validated_lower >= validated_upper:
            raise ValueError(
                f"Lower fitting bound must be smaller than upper "
                f"fitting bound for parameter {self.name!r}."
            )

        if self.value < validated_lower:
            raise ValueError(
                f"Current value {self.value} of parameter "
                f"{self.name!r} is below the proposed lower bound "
                f"{validated_lower}."
            )

        if self.value > validated_upper:
            raise ValueError(
                f"Current value {self.value} of parameter "
                f"{self.name!r} is above the proposed upper bound "
                f"{validated_upper}."
            )

        self.lower = validated_lower
        self.upper = validated_upper

    def set_standard_error(
        self,
        stderr: float | None,
    ) -> None:
        """
        Assign or clear the estimated standard error.
        """
        if stderr is None:
            self.stderr = None
            return

        self.stderr = self._validate_standard_error(stderr)

    def fix(
        self,
        value: float | None = None,
    ) -> None:
        """
        Mark the parameter as fixed.

        If a value is supplied, assign it before fixing the parameter.
        """
        if value is not None:
            self.set_value(
                value,
                update_initial=True,
            )

        self.fixed = True

    def release(self) -> None:
        """
        Mark the parameter as free.
        """
        self.fixed = False

    def reset(self) -> None:
        """
        Restore the initial value and clear the standard error.
        """
        self.value = self.initial_value
        self.stderr = None

    def copy(self) -> Parameter:
        """
        Return an independent copy of the parameter.
        """
        copied_parameter = Parameter(
            specification=self.specification,
            value=self.value,
            lower=self.lower,
            upper=self.upper,
            fixed=self.fixed,
            stderr=self.stderr,
        )

        copied_parameter.initial_value = self.initial_value

        return copied_parameter

    def _validate_bound(
        self,
        value: float,
        *,
        bound_name: str,
    ) -> float:
        """
        Validate a fitting bound against the mathematical domain.
        """
        if isinstance(value, bool):
            raise TypeError(
                f"{bound_name} bound for parameter {self.name!r} "
                "must be numerical, not Boolean."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"{bound_name} bound for parameter {self.name!r} "
                f"must be numerical; received {value!r}."
            ) from error

        if numeric_value < self.specification.lower:
            raise ValueError(
                f"{bound_name.capitalize()} fitting bound for parameter "
                f"{self.name!r} cannot be below its mathematical lower "
                f"bound {self.specification.lower}; received "
                f"{numeric_value}."
            )

        if numeric_value > self.specification.upper:
            raise ValueError(
                f"{bound_name.capitalize()} fitting bound for parameter "
                f"{self.name!r} cannot exceed its mathematical upper "
                f"bound {self.specification.upper}; received "
                f"{numeric_value}."
            )

        return numeric_value

    def _validate_bound_order(self) -> None:
        """
        Verify that the lower fitting bound is below the upper bound.
        """
        if self.lower >= self.upper:
            raise ValueError(
                f"Lower fitting bound must be smaller than upper "
                f"fitting bound for parameter {self.name!r}; "
                f"received lower={self.lower} and upper={self.upper}."
            )

    def _validate_value_within_fitting_bounds(self) -> None:
        """
        Verify that the parameter value lies inside its fitting bounds.
        """
        if self.value < self.lower:
            raise ValueError(
                f"Value {self.value} of parameter {self.name!r} is "
                f"below its fitting lower bound {self.lower}."
            )

        if self.value > self.upper:
            raise ValueError(
                f"Value {self.value} of parameter {self.name!r} is "
                f"above its fitting upper bound {self.upper}."
            )

    def _validate_standard_error(
        self,
        stderr: float,
    ) -> float:
        """
        Validate an estimated standard error.
        """
        if isinstance(stderr, bool):
            raise TypeError(
                f"Standard error for parameter {self.name!r} must be "
                "numerical, not Boolean."
            )

        try:
            numeric_stderr = float(stderr)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"Standard error for parameter {self.name!r} must be "
                f"numerical; received {stderr!r}."
            ) from error

        if not isfinite(numeric_stderr):
            raise ValueError(
                f"Standard error for parameter {self.name!r} must be "
                f"finite; received {numeric_stderr}."
            )

        if numeric_stderr < 0.0:
            raise ValueError(
                f"Standard error for parameter {self.name!r} cannot "
                f"be negative; received {numeric_stderr}."
            )

        return numeric_stderr