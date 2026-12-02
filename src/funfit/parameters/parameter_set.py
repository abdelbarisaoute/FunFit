from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from funfit.parameters.parameter import Parameter


if TYPE_CHECKING:
    from funfit.models.base import BaseModel


FloatArray = NDArray[np.float64]


class ParameterSet:
    """
    Ordered collection of parameters for one model.

    Parameter order is preserved because numerical optimizers represent
    model parameters using ordered arrays rather than dictionaries.

    Parameters
    ----------
    parameters:
        Iterable of Parameter objects. Parameter names must be unique.
    """

    def __init__(
        self,
        parameters: Iterable[Parameter],
    ) -> None:
        self._parameters: dict[str, Parameter] = {}

        for parameter in parameters:
            self.add(parameter)

        if not self._parameters:
            raise ValueError(
                "A ParameterSet must contain at least one parameter."
            )

    @classmethod
    def from_model(
        cls,
        model: BaseModel,
    ) -> ParameterSet:
        """
        Construct a parameter set using a model's specifications.

        Every parameter initially uses:

        - the model specification's default value;
        - the model specification's mathematical bounds;
        - free fitting status;
        - no standard error.
        """
        parameters = [
            Parameter(specification=specification)
            for specification in model.parameters
        ]

        return cls(parameters)

    def add(
        self,
        parameter: Parameter,
    ) -> None:
        """
        Add a parameter to the collection.

        Raises
        ------
        TypeError
            If the supplied object is not a Parameter.

        ValueError
            If another parameter has the same name.
        """
        if not isinstance(parameter, Parameter):
            raise TypeError(
                "Only Parameter objects can be added to a ParameterSet."
            )

        if parameter.name in self._parameters:
            raise ValueError(
                f"Parameter {parameter.name!r} already exists in "
                "this ParameterSet."
            )

        self._parameters[parameter.name] = parameter

    def __getitem__(
        self,
        name: str,
    ) -> Parameter:
        """
        Return a parameter by name.
        """
        try:
            return self._parameters[name]
        except KeyError as error:
            raise KeyError(
                f"Unknown parameter {name!r}. "
                f"Available parameters: {self.names}."
            ) from error

    def __contains__(
        self,
        name: object,
    ) -> bool:
        """
        Return whether a parameter name belongs to the set.
        """
        return name in self._parameters

    def __iter__(self) -> Iterator[Parameter]:
        """
        Iterate over parameters in canonical order.
        """
        return iter(self._parameters.values())

    def __len__(self) -> int:
        """
        Return the number of parameters.
        """
        return len(self._parameters)

    def __repr__(self) -> str:
        """
        Return a concise representation of the parameter set.
        """
        parameter_text = ", ".join(
            f"{parameter.name}={parameter.value}"
            for parameter in self
        )

        return f"ParameterSet({parameter_text})"

    @property
    def names(self) -> tuple[str, ...]:
        """
        Return all parameter names in canonical order.
        """
        return tuple(self._parameters)

    @property
    def free_names(self) -> tuple[str, ...]:
        """
        Return names of parameters varied by the optimizer.
        """
        return tuple(
            parameter.name
            for parameter in self
            if parameter.free
        )

    @property
    def fixed_names(self) -> tuple[str, ...]:
        """
        Return names of parameters excluded from optimization.
        """
        return tuple(
            parameter.name
            for parameter in self
            if parameter.fixed
        )

    @property
    def number_of_parameters(self) -> int:
        """
        Return the total number of parameters.
        """
        return len(self)

    @property
    def number_of_free_parameters(self) -> int:
        """
        Return the number of parameters varied by the optimizer.
        """
        return sum(
            parameter.free
            for parameter in self
        )

    @property
    def number_of_fixed_parameters(self) -> int:
        """
        Return the number of fixed parameters.
        """
        return sum(
            parameter.fixed
            for parameter in self
        )

    def to_mapping(self) -> dict[str, float]:
        """
        Return all current values indexed by parameter name.
        """
        return {
            parameter.name: float(parameter.value)
            for parameter in self
        }

    def initial_mapping(self) -> dict[str, float]:
        """
        Return all original values indexed by parameter name.
        """
        return {
            parameter.name: float(parameter.initial_value)
            for parameter in self
        }

    def lower_bounds_mapping(self) -> dict[str, float]:
        """
        Return all lower fitting bounds by parameter name.
        """
        return {
            parameter.name: float(parameter.lower)
            for parameter in self
        }

    def upper_bounds_mapping(self) -> dict[str, float]:
        """
        Return all upper fitting bounds by parameter name.
        """
        return {
            parameter.name: float(parameter.upper)
            for parameter in self
        }

    def free_values(self) -> FloatArray:
        """
        Return current values of free parameters in canonical order.
        """
        return np.asarray(
            [
                parameter.value
                for parameter in self
                if parameter.free
            ],
            dtype=float,
        )

    def free_initial_values(self) -> FloatArray:
        """
        Return initial values of free parameters.
        """
        return np.asarray(
            [
                parameter.initial_value
                for parameter in self
                if parameter.free
            ],
            dtype=float,
        )

    def free_lower_bounds(self) -> FloatArray:
        """
        Return lower fitting bounds of free parameters.
        """
        return np.asarray(
            [
                parameter.lower
                for parameter in self
                if parameter.free
            ],
            dtype=float,
        )

    def free_upper_bounds(self) -> FloatArray:
        """
        Return upper fitting bounds of free parameters.
        """
        return np.asarray(
            [
                parameter.upper
                for parameter in self
                if parameter.free
            ],
            dtype=float,
        )

    def free_bounds(
        self,
    ) -> tuple[FloatArray, FloatArray]:
        """
        Return optimizer bounds for all free parameters.

        Returns
        -------
        tuple
            ``(lower_bounds, upper_bounds)``.
        """
        return (
            self.free_lower_bounds(),
            self.free_upper_bounds(),
        )

    def update_values(
        self,
        values: Mapping[str, float],
        *,
        update_initial: bool = False,
    ) -> None:
        """
        Update one or more parameters using named values.

        Parameters
        ----------
        values:
            Mapping from parameter names to new values.

        update_initial:
            If True, also replace the stored initial values.
        """
        unknown_names = set(values) - set(self.names)

        if unknown_names:
            raise KeyError(
                f"Unknown parameters: {sorted(unknown_names)}."
            )

        validated_values: dict[str, float] = {}

        for name, value in values.items():
            parameter = self[name]

            validated_value = parameter.specification.validate(value)

            if validated_value < parameter.lower:
                raise ValueError(
                    f"Value for parameter {name!r} is below its "
                    f"fitting lower bound {parameter.lower}."
                )

            if validated_value > parameter.upper:
                raise ValueError(
                    f"Value for parameter {name!r} is above its "
                    f"fitting upper bound {parameter.upper}."
                )

            validated_values[name] = validated_value

        for name, value in validated_values.items():
            self[name].set_value(
                value,
                update_initial=update_initial,
            )

    def update_from_free_values(
        self,
        values: ArrayLike,
        *,
        update_initial: bool = False,
    ) -> None:
        """
        Update free parameters from an ordered numerical vector.

        Fixed parameters remain unchanged.
        """
        values_array = np.asarray(values, dtype=float)

        if values_array.ndim != 1:
            raise ValueError(
                "The free-parameter vector must be one-dimensional."
            )

        expected_size = self.number_of_free_parameters

        if values_array.size != expected_size:
            raise ValueError(
                f"Expected {expected_size} free parameter values, "
                f"but received {values_array.size}."
            )

        values_by_name = dict(
            zip(
                self.free_names,
                values_array.tolist(),
                strict=True,
            )
        )

        self.update_values(
            values_by_name,
            update_initial=update_initial,
        )

    def set_bounds(
        self,
        bounds: Mapping[str, tuple[float, float]],
    ) -> None:
        """
        Update fitting bounds using parameter names.

        Validation is completed for every proposed bound before any
        parameter is modified. This prevents partial updates.
        """
        unknown_names = set(bounds) - set(self.names)

        if unknown_names:
            raise KeyError(
                f"Unknown parameters: {sorted(unknown_names)}."
            )

        copied_parameters = {
            name: self[name].copy()
            for name in bounds
        }

        for name, parameter_bounds in bounds.items():
            if len(parameter_bounds) != 2:
                raise ValueError(
                    f"Bounds for parameter {name!r} must contain "
                    "exactly two values."
                )

            lower, upper = parameter_bounds

            copied_parameters[name].set_bounds(
                lower=lower,
                upper=upper,
            )

        for name, copied_parameter in copied_parameters.items():
            self[name].set_bounds(
                lower=float(copied_parameter.lower),
                upper=float(copied_parameter.upper),
            )

    def fix(
        self,
        name: str,
        value: float | None = None,
    ) -> None:
        """
        Fix one parameter, optionally assigning a new value.
        """
        self[name].fix(value)

    def release(
        self,
        name: str,
    ) -> None:
        """
        Release one fixed parameter.
        """
        self[name].release()

    def reset(self) -> None:
        """
        Restore every parameter's initial value and clear errors.
        """
        for parameter in self:
            parameter.reset()

    def clear_standard_errors(self) -> None:
        """
        Remove all stored parameter standard errors.
        """
        for parameter in self:
            parameter.set_standard_error(None)

    def copy(self) -> ParameterSet:
        """
        Return a deep copy of the parameter state.

        ParameterSpec objects remain shared because they are immutable.
        Individual mutable Parameter objects are copied.
        """
        return ParameterSet(
            parameter.copy()
            for parameter in self
        )