from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from collections.abc import Mapping

from funfit.models.base import BaseModel, FloatArray
from funfit.parameters import ParameterSpec

from funfit.models.registry import register_model

FloatArray = NDArray[np.float64]


def stretched_exponential(
    time: ArrayLike,
    amplitude: float,
    timescale: float,
    stretching: float,
    offset: float,
) -> FloatArray:
    r"""
    Evaluate a stretched or compressed exponential relaxation.

    The model is

        y(t) = A exp[-(t / tau)^beta] + c

    Parameters
    ----------
    time:
        Independent time values. All values must be finite and
        non-negative.

    amplitude:
        Relaxation amplitude above the long-time offset.

    timescale:
        Positive characteristic relaxation timescale.

    stretching:
        Positive stretching or compression exponent.

        Values between zero and one describe stretched relaxation.
        A value of one gives ordinary exponential relaxation.
        Values greater than one describe compressed relaxation.

    offset:
        Long-time asymptotic value.

    Returns
    -------
    numpy.ndarray
        Model values with the same shape as the input time array.

    Raises
    ------
    ValueError
        If the input is empty, non-finite, contains negative time
        values, or uses non-positive timescale or stretching values.
    """
    time_array = np.asarray(time, dtype=float)

    if time_array.size == 0:
        raise ValueError("The time array cannot be empty.")

    if not np.all(np.isfinite(time_array)):
        raise ValueError(
            "The time array must contain only finite values."
        )

    if np.any(time_array < 0.0):
        raise ValueError(
            "The stretched-exponential model requires "
            "non-negative time values."
        )

    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite.")

    if not np.isfinite(timescale) or timescale <= 0.0:
        raise ValueError("timescale must be finite and positive.")

    if not np.isfinite(stretching) or stretching <= 0.0:
        raise ValueError("stretching must be finite and positive.")

    if not np.isfinite(offset):
        raise ValueError("offset must be finite.")

    exponent = -((time_array / timescale) ** stretching)

    return np.asarray(
        amplitude * np.exp(exponent) + offset,
        dtype=float,
    )

_POSITIVE_FLOAT = np.nextafter(0.0, 1.0)

@register_model
class StretchedExponential(BaseModel):
    r"""
    Stretched or compressed exponential relaxation model.

    The mathematical expression is

        y(t) = A exp[-(t / tau)^beta] + c

    where:

    - ``amplitude`` corresponds to A;
    - ``timescale`` corresponds to tau;
    - ``stretching`` corresponds to beta;
    - ``offset`` corresponds to c.
    """

    name = "stretched_exponential"
    display_name = "Stretched exponential"
    category = "relaxation"

    parameters = (
        ParameterSpec(
            name="amplitude",
            symbol="A",
            default=1.0,
            description=(
                "Relaxation amplitude above the long-time offset."
            ),
        ),
        ParameterSpec(
            name="timescale",
            symbol="tau",
            default=1.0,
            lower=_POSITIVE_FLOAT,
            unit="same unit as the independent variable",
            description="Characteristic relaxation timescale.",
        ),
        ParameterSpec(
            name="stretching",
            symbol="beta",
            default=1.0,
            lower=_POSITIVE_FLOAT,
            description="Stretching or compression exponent.",
        ),
        ParameterSpec(
            name="offset",
            symbol="c",
            default=0.0,
            description="Long-time asymptotic value.",
        ),
    )

    def evaluate(
        self,
        x: FloatArray,
        parameters: Mapping[str, float],
    ) -> FloatArray:
        """
        Evaluate the stretched-exponential expression.
        """
        return stretched_exponential(
            time=x,
            amplitude=parameters["amplitude"],
            timescale=parameters["timescale"],
            stretching=parameters["stretching"],
            offset=parameters["offset"],
        )

    def value_at_zero(
        self,
        parameters: Mapping[str, float],
    ) -> float:
        """
        Return the analytical value at t = 0.

        For this model:

            y(0) = A + c
        """
        validated = self.validate_parameters(parameters)

        return (
            validated["amplitude"]
            + validated["offset"]
        )

    def value_at_timescale(
        self,
        parameters: Mapping[str, float],
    ) -> float:
        """
        Return the analytical value at t = tau.

        For every positive beta:

            y(tau) = A / e + c
        """
        validated = self.validate_parameters(parameters)

        return (
            validated["amplitude"] / np.e
            + validated["offset"]
        )

    def asymptote(
        self,
        parameters: Mapping[str, float],
    ) -> float:
        """
        Return the long-time asymptotic value.
        """
        validated = self.validate_parameters(parameters)
        return validated["offset"]