from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Any

from funfit.parameters import Parameter, ParameterSet


if TYPE_CHECKING:
    from funfit.models.base import BaseModel


@dataclass(slots=True)
class InitializationResult:
    """
    Structured output produced by a parameter initializer.

    Parameters
    ----------
    values:
        Initial parameter values indexed by parameter name.

    lower_bounds:
        Suggested lower fitting bounds indexed by parameter name.

    upper_bounds:
        Suggested upper fitting bounds indexed by parameter name.

    method:
        Name of the initialization method used.

    success:
        Whether the initializer produced a complete usable result.

    warnings:
        Non-fatal warnings generated during initialization.

    diagnostics:
        Optional intermediate values and quality information produced
        by the initialization algorithm.
    """

    values: dict[str, float]
    lower_bounds: dict[str, float]
    upper_bounds: dict[str, float]
    method: str
    success: bool = True
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Normalize and validate the initialization result.
        """
        if not isinstance(self.method, str):
            raise TypeError(
                "Initialization method must be a string."
            )

        if not self.method:
            raise ValueError(
                "Initialization method cannot be empty."
            )

        if not isinstance(self.success, bool):
            raise TypeError(
                "Initialization success status must be Boolean."
            )

        self.values = self._validate_values_mapping(
            self.values
        )

        self.lower_bounds = self._validate_bounds_mapping(
            self.lower_bounds,
            mapping_name="lower_bounds",
        )

        self.upper_bounds = self._validate_bounds_mapping(
            self.upper_bounds,
            mapping_name="upper_bounds",
        )

        self._validate_parameter_names()
        self._validate_bounds_and_values()

        self.warnings = self._validate_warnings(
            self.warnings
        )

        if not isinstance(self.diagnostics, dict):
            raise TypeError(
                "Initialization diagnostics must be a dictionary."
            )

        self.diagnostics = dict(self.diagnostics)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """
        Return parameter names in initialization order.
        """
        return tuple(self.values)

    @property
    def number_of_parameters(self) -> int:
        """
        Return the number of initialized parameters.
        """
        return len(self.values)

    @property
    def has_warnings(self) -> bool:
        """
        Return whether initialization produced warnings.
        """
        return bool(self.warnings)

    def value(
        self,
        name: str,
    ) -> float:
        """
        Return one initial parameter value.
        """
        try:
            return self.values[name]
        except KeyError as error:
            raise KeyError(
                f"Unknown initialized parameter {name!r}. "
                f"Available parameters: {self.parameter_names}."
            ) from error

    def bounds(
        self,
        name: str,
    ) -> tuple[float, float]:
        """
        Return the suggested bounds for one parameter.
        """
        if name not in self.values:
            raise KeyError(
                f"Unknown initialized parameter {name!r}. "
                f"Available parameters: {self.parameter_names}."
            )

        return (
            self.lower_bounds[name],
            self.upper_bounds[name],
        )

    def create_parameter_set(
        self,
        model: BaseModel,
    ) -> ParameterSet:
        """
        Create a ParameterSet for the supplied model.

        The initialized values and suggested bounds are validated against
        each model parameter's mathematical specification.

        Parameters
        ----------
        model:
            Model whose parameters are being initialized.

        Returns
        -------
        ParameterSet
            Independent parameter state ready for later optimization.

        Raises
        ------
        ValueError
            If the initialization parameters do not match the model.
        """
        model_names = model.parameter_names

        if set(self.parameter_names) != set(model_names):
            missing = set(model_names) - set(self.parameter_names)
            unexpected = set(self.parameter_names) - set(model_names)

            messages: list[str] = []

            if missing:
                messages.append(
                    f"missing parameters {sorted(missing)}"
                )

            if unexpected:
                messages.append(
                    f"unexpected parameters {sorted(unexpected)}"
                )

            details = "; ".join(messages)

            raise ValueError(
                f"Initialization result does not match model "
                f"{model.name!r}: {details}."
            )

        parameters: list[Parameter] = []

        for specification in model.parameters:
            name = specification.name

            parameter = Parameter(
                specification=specification,
                value=self.values[name],
                lower=self.lower_bounds[name],
                upper=self.upper_bounds[name],
            )

            parameters.append(parameter)

        return ParameterSet(parameters)

    def copy(self) -> InitializationResult:
        """
        Return an independent copy of the initialization result.
        """
        return InitializationResult(
            values=dict(self.values),
            lower_bounds=dict(self.lower_bounds),
            upper_bounds=dict(self.upper_bounds),
            method=self.method,
            success=self.success,
            warnings=tuple(self.warnings),
            diagnostics=dict(self.diagnostics),
        )

    def _validate_values_mapping(
        self,
        values: object,
    ) -> dict[str, float]:
        """
        Validate initial parameter values.
        """
        if not isinstance(values, dict):
            raise TypeError(
                "Initialization values must be a dictionary."
            )

        if not values:
            raise ValueError(
                "Initialization values cannot be empty."
            )

        validated: dict[str, float] = {}

        for name, value in values.items():
            self._validate_parameter_name(name)

            numeric_value = self._convert_number(
                value,
                context=f"Initial value for parameter {name!r}",
                require_finite=True,
            )

            validated[name] = numeric_value

        return validated

    def _validate_bounds_mapping(
        self,
        bounds: object,
        *,
        mapping_name: str,
    ) -> dict[str, float]:
        """
        Validate one parameter-bound mapping.
        """
        if not isinstance(bounds, dict):
            raise TypeError(
                f"{mapping_name} must be a dictionary."
            )

        validated: dict[str, float] = {}

        for name, value in bounds.items():
            self._validate_parameter_name(name)

            numeric_value = self._convert_number(
                value,
                context=(
                    f"Bound for parameter {name!r} in "
                    f"{mapping_name}"
                ),
                require_finite=False,
            )

            validated[name] = numeric_value

        return validated

    def _validate_parameter_names(self) -> None:
        """
        Require values and bound mappings to use identical names.
        """
        value_names = set(self.values)
        lower_names = set(self.lower_bounds)
        upper_names = set(self.upper_bounds)

        if value_names != lower_names:
            missing = value_names - lower_names
            unexpected = lower_names - value_names

            raise ValueError(
                "lower_bounds parameter names do not match values. "
                f"Missing: {sorted(missing)}; "
                f"unexpected: {sorted(unexpected)}."
            )

        if value_names != upper_names:
            missing = value_names - upper_names
            unexpected = upper_names - value_names

            raise ValueError(
                "upper_bounds parameter names do not match values. "
                f"Missing: {sorted(missing)}; "
                f"unexpected: {sorted(unexpected)}."
            )

    def _validate_bounds_and_values(self) -> None:
        """
        Validate bound order and initial-value interiority.
        """
        for name, value in self.values.items():
            lower = self.lower_bounds[name]
            upper = self.upper_bounds[name]

            if lower >= upper:
                raise ValueError(
                    f"Lower bound must be smaller than upper bound "
                    f"for parameter {name!r}; received lower={lower} "
                    f"and upper={upper}."
                )

            if value < lower:
                raise ValueError(
                    f"Initial value {value} for parameter {name!r} "
                    f"is below its lower bound {lower}."
                )

            if value > upper:
                raise ValueError(
                    f"Initial value {value} for parameter {name!r} "
                    f"is above its upper bound {upper}."
                )

    @staticmethod
    def _validate_warnings(
        warnings: object,
    ) -> tuple[str, ...]:
        """
        Validate and normalize initialization warnings.
        """
        if not isinstance(warnings, (tuple, list)):
            raise TypeError(
                "Initialization warnings must be a tuple or list."
            )

        validated: list[str] = []

        for warning in warnings:
            if not isinstance(warning, str):
                raise TypeError(
                    "Every initialization warning must be a string."
                )

            if warning:
                validated.append(warning)

        return tuple(validated)

    @staticmethod
    def _validate_parameter_name(
        name: object,
    ) -> None:
        """
        Validate one parameter name.
        """
        if not isinstance(name, str):
            raise TypeError(
                "Initialization parameter names must be strings."
            )

        if not name:
            raise ValueError(
                "Initialization parameter names cannot be empty."
            )

        if not name.isidentifier():
            raise ValueError(
                f"Initialization parameter name {name!r} is not a "
                "valid Python identifier."
            )

    @staticmethod
    def _convert_number(
        value: object,
        *,
        context: str,
        require_finite: bool,
    ) -> float:
        """
        Convert and validate one numerical value.
        """
        if isinstance(value, bool):
            raise TypeError(
                f"{context} must be numerical, not Boolean."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"{context} must be numerical; received {value!r}."
            ) from error

        if require_finite and not isfinite(numeric_value):
            raise ValueError(
                f"{context} must be finite; received "
                f"{numeric_value}."
            )

        return numeric_value