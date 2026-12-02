from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from funfit.parameters import ParameterSpec


FloatArray = NDArray[np.float64]


class BaseModel(ABC):
    """
    Abstract base class for all FunFit mathematical models.

    A model is responsible for:

    - declaring its parameter specifications;
    - validating its independent-variable values;
    - validating its parameter values;
    - evaluating its mathematical expression.

    A model is not responsible for initialization, optimization,
    statistical diagnostics, or plotting.
    """

    name: str
    display_name: str
    category: str
    parameters: Sequence[ParameterSpec]

    @abstractmethod
    def evaluate(
        self,
        x: FloatArray,
        parameters: Mapping[str, float],
    ) -> FloatArray:
        """
        Evaluate the model using validated inputs.

        Subclasses implement this method. The public ``__call__`` method
        handles validation before calling ``evaluate``.
        """
        raise NotImplementedError

    def __call__(
        self,
        x: ArrayLike,
        **parameters: float,
    ) -> FloatArray:
        """
        Validate the input and evaluate the model.

        Parameters are supplied by name to make model calls readable and
        prevent silent parameter-order errors.
        """
        x_array = self.validate_x(x)
        validated_parameters = self.validate_parameters(parameters)

        prediction = np.asarray(
            self.evaluate(x_array, validated_parameters),
            dtype=float,
        )

        if prediction.shape != x_array.shape:
            raise ValueError(
                f"Model {self.name!r} returned shape "
                f"{prediction.shape}, but x has shape {x_array.shape}."
            )

        if not np.all(np.isfinite(prediction)):
            raise ValueError(
                f"Model {self.name!r} produced non-finite values."
            )

        return prediction

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """
        Return parameter names in canonical model order.
        """
        return tuple(
            specification.name
            for specification in self.parameters
        )

    @property
    def number_of_parameters(self) -> int:
        """
        Return the number of model parameters.
        """
        return len(self.parameters)

    def default_parameters(self) -> dict[str, float]:
        """
        Return the model's default parameter values.
        """
        return {
            specification.name: specification.default
            for specification in self.parameters
        }

    def default_bounds(
        self,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """
        Return default lower and upper bounds by parameter name.
        """
        lower = {
            specification.name: specification.lower
            for specification in self.parameters
        }

        upper = {
            specification.name: specification.upper
            for specification in self.parameters
        }

        return lower, upper

    def parameter_specification(
        self,
        name: str,
    ) -> ParameterSpec:
        """
        Return the specification associated with a parameter name.
        """
        for specification in self.parameters:
            if specification.name == name:
                return specification

        raise KeyError(
            f"Model {self.name!r} has no parameter named {name!r}. "
            f"Available parameters: {self.parameter_names}."
        )

    def validate_parameters(
        self,
        parameters: Mapping[str, Any],
    ) -> dict[str, float]:
        """
        Validate parameter names and numerical values.

        Returns parameters as ordinary Python floats in the model's
        canonical parameter order.
        """
        expected = set(self.parameter_names)
        received = set(parameters)

        missing = expected - received
        unexpected = received - expected

        if missing:
            raise ValueError(
                f"Missing parameters for model {self.name!r}: "
                f"{sorted(missing)}."
            )

        if unexpected:
            raise ValueError(
                f"Unexpected parameters for model {self.name!r}: "
                f"{sorted(unexpected)}."
            )

        validated: dict[str, float] = {}

        for specification in self.parameters:
            value = parameters[specification.name]

            validated[specification.name] = (
                specification.validate(value)
            )

        return validated

    @staticmethod
    def validate_x(x: ArrayLike) -> FloatArray:
        """
        Convert and validate a one-dimensional independent variable.
        """
        try:
            x_array = np.asarray(x, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "The independent variable x must contain numerical values."
            ) from error

        if x_array.ndim != 1:
            raise ValueError(
                "The independent variable x must be one-dimensional."
            )

        if x_array.size == 0:
            raise ValueError(
                "The independent variable x cannot be empty."
            )

        if not np.all(np.isfinite(x_array)):
            raise ValueError(
                "The independent variable x must contain only "
                "finite values."
            )

        return x_array

    def parameter_vector(
        self,
        parameters: Mapping[str, Any],
    ) -> FloatArray:
        """
        Convert named parameters into an ordered numerical vector.

        This representation will later be passed to optimization backends.
        """
        validated = self.validate_parameters(parameters)

        return np.asarray(
            [
                validated[name]
                for name in self.parameter_names
            ],
            dtype=float,
        )

    def parameter_mapping(
        self,
        values: ArrayLike,
    ) -> dict[str, float]:
        """
        Convert an ordered parameter vector into named parameters.
        """
        values_array = np.asarray(values, dtype=float)

        if values_array.ndim != 1:
            raise ValueError(
                "The parameter vector must be one-dimensional."
            )

        if len(values_array) != self.number_of_parameters:
            raise ValueError(
                f"Model {self.name!r} expects "
                f"{self.number_of_parameters} parameter values, "
                f"but received {len(values_array)}."
            )

        parameters = dict(
            zip(
                self.parameter_names,
                values_array.tolist(),
                strict=True,
            )
        )

        return self.validate_parameters(parameters)

    def scipy_function(
        self,
    ) -> Callable[..., FloatArray]:
        """
        Return a positional function compatible with SciPy.

        FunFit's public interface uses named parameters:

            model(x, amplitude=..., timescale=...)

        SciPy optimizers expect positional parameters:

            function(x, amplitude, timescale, ...)
        """
        parameter_names = self.parameter_names

        def function(
            x: ArrayLike,
            *values: float,
        ) -> FloatArray:
            if len(values) != len(parameter_names):
                raise ValueError(
                    f"Model {self.name!r} expects "
                    f"{len(parameter_names)} parameter values, "
                    f"but received {len(values)}."
                )

            parameters = dict(
                zip(
                    parameter_names,
                    values,
                    strict=True,
                )
            )

            return self(x, **parameters)

        return function