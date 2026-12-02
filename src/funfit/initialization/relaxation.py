from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from funfit.initialization.base import BaseInitializer
from funfit.initialization.result import InitializationResult
from funfit.models import StretchedExponential
from funfit.models.base import BaseModel


@dataclass(frozen=True, slots=True)
class StretchedExponentialInitializer(BaseInitializer):
    """
    Automatic initializer for a stretched-exponential model.

    The model is

        y(t) = A exp[-(t / tau)^beta] + c.

    The offset and amplitude are estimated from the late-time and
    early-time levels. The timescale and stretching exponent are then
    estimated using the transformed relation

        log[-log(g)] = beta log(t) - beta log(tau),

    where

        g = (y - c) / A.

    If the transformed regression cannot be used reliably, the
    initializer falls back to beta = 1 and a median positive timescale.
    """

    name: str = "stretched_exponential_auto"

    edge_fraction: float = 0.1
    minimum_edge_points: int = 3

    normalized_lower: float = 0.15
    normalized_upper: float = 0.85

    beta_lower: float = 0.05
    beta_upper: float = 2.0

    timescale_lower_factor: float = 1.0e-2
    timescale_upper_factor: float = 100.0

    amplitude_bound_factor: float = 3.0
    offset_bound_factor: float = 2.0

    minimum_regression_points: int = 3

    def __post_init__(self) -> None:
        """
        Validate initializer configuration.
        """
        if not 0.0 < self.edge_fraction <= 0.5:
            raise ValueError(
                "edge_fraction must satisfy 0 < edge_fraction <= 0.5."
            )

        if self.minimum_edge_points < 1:
            raise ValueError(
                "minimum_edge_points must be at least one."
            )

        if not (
            0.0
            < self.normalized_lower
            < self.normalized_upper
            < 1.0
        ):
            raise ValueError(
                "The normalized fitting interval must satisfy "
                "0 < lower < upper < 1."
            )

        if not 0.0 < self.beta_lower < self.beta_upper:
            raise ValueError(
                "Beta bounds must satisfy 0 < lower < upper."
            )

        if self.timescale_lower_factor <= 0.0:
            raise ValueError(
                "timescale_lower_factor must be positive."
            )

        if self.timescale_upper_factor <= 1.0:
            raise ValueError(
                "timescale_upper_factor must be greater than one."
            )

        if self.amplitude_bound_factor <= 1.0:
            raise ValueError(
                "amplitude_bound_factor must be greater than one."
            )

        if self.offset_bound_factor <= 0.0:
            raise ValueError(
                "offset_bound_factor must be positive."
            )

        if self.minimum_regression_points < 2:
            raise ValueError(
                "minimum_regression_points must be at least two."
            )

    def initialize(
        self,
        model: BaseModel,
        x: ArrayLike,
        y: ArrayLike,
    ) -> InitializationResult:
        """
        Estimate stretched-exponential values and fitting bounds.

        Parameters
        ----------
        model:
            A StretchedExponential model.

        x:
            Time observations.

        y:
            Measured response values.

        Returns
        -------
        InitializationResult
            Initial values, working bounds, diagnostics, and warnings.
        """
        if not isinstance(model, StretchedExponential):
            raise TypeError(
                "StretchedExponentialInitializer requires a "
                "StretchedExponential model."
            )

        time, observations, preparation_warnings = self.prepare_data(
            x,
            y,
            minimum_points=max(
                4,
                self.minimum_edge_points * 2,
            ),
        )

        if np.any(time < 0.0):
            raise ValueError(
                "Stretched-exponential initialization requires "
                "non-negative time values."
            )

        positive_time = time[time > 0.0]

        if positive_time.size == 0:
            raise ValueError(
                "At least one strictly positive time value is required."
            )

        warnings = list(preparation_warnings)

        edge_count = max(
            self.minimum_edge_points,
            int(np.ceil(self.edge_fraction * time.size)),
        )

        edge_count = min(
            edge_count,
            time.size // 2,
        )

        early_values = observations[:edge_count]
        late_values = observations[-edge_count:]

        offset_guess = float(
            np.median(late_values)
        )

        early_level = float(
            np.median(early_values)
        )

        amplitude_guess = (
            early_level - offset_guess
        )

        data_min = float(np.min(observations))
        data_max = float(np.max(observations))
        data_range = data_max - data_min

        numerical_scale = max(
            abs(data_min),
            abs(data_max),
            data_range,
            1.0,
        )

        amplitude_tolerance = (
            np.finfo(float).eps
            * numerical_scale
            * 100.0
        )

        amplitude_method = "early_minus_late_median"

        if abs(amplitude_guess) <= amplitude_tolerance:
            endpoint_difference = float(
                observations[0] - observations[-1]
            )

            if abs(endpoint_difference) > amplitude_tolerance:
                amplitude_guess = endpoint_difference
                amplitude_method = "endpoint_difference"

                warnings.append(
                    "The early and late medians produced a nearly zero "
                    "amplitude. The endpoint difference was used."
                )
            else:
                raise ValueError(
                    "The data do not contain a measurable relaxation "
                    "amplitude."
                )

        normalized = (
            observations - offset_guess
        ) / amplitude_guess

        regression_mask = (
            (time > 0.0)
            & np.isfinite(normalized)
            & (normalized > self.normalized_lower)
            & (normalized < self.normalized_upper)
        )

        regression_count = int(
            np.count_nonzero(regression_mask)
        )

        initialization_method = (
            "double_log_regression"
        )

        regression_slope: float | None = None
        regression_intercept: float | None = None

        if regression_count >= self.minimum_regression_points:
            log_time = np.log(
                time[regression_mask]
            )

            transformed = np.log(
                -np.log(
                    normalized[regression_mask]
                )
            )

            valid_regression = (
                np.isfinite(log_time)
                & np.isfinite(transformed)
            )

            valid_count = int(
                np.count_nonzero(valid_regression)
            )

            if valid_count >= self.minimum_regression_points:
                slope, intercept = np.polyfit(
                    log_time[valid_regression],
                    transformed[valid_regression],
                    deg=1,
                )
                regression_slope = float(slope)
                regression_intercept = float(intercept)
            else:
                regression_slope = None
                regression_intercept = None
        else:
            valid_count = regression_count

        regression_is_usable = (
            regression_slope is not None
            and regression_intercept is not None
            and np.isfinite(regression_slope)
            and np.isfinite(regression_intercept)
            and regression_slope > np.finfo(float).eps
        )

        minimum_positive_time = float(
            np.min(positive_time)
        )

        maximum_time = float(
            np.max(time)
        )

        if regression_is_usable:
            beta_guess = float(
                np.clip(
                    regression_slope,
                    self.beta_lower,
                    self.beta_upper,
                )
            )

            logarithmic_timescale = (
                -regression_intercept
                / regression_slope
            )

            maximum_logarithm = np.log(
                np.finfo(float).max
            )

            minimum_logarithm = np.log(
                np.finfo(float).tiny
            )

            logarithmic_timescale = float(
                np.clip(
                    logarithmic_timescale,
                    minimum_logarithm,
                    maximum_logarithm,
                )
            )

            timescale_guess = float(
                np.exp(logarithmic_timescale)
            )

            if beta_guess != regression_slope:
                warnings.append(
                    "The transformed-regression stretching estimate "
                    "was clipped to the configured beta interval."
                )
        else:
            beta_guess = 1.0
            timescale_guess = float(
                np.median(positive_time)
            )

            initialization_method = (
                "median_timescale_fallback"
            )

            warnings.append(
                "The double-log regression was unavailable or "
                "unstable. beta = 1 and the median positive time "
                "were used as fallback estimates."
            )

        timescale_lower = max(
            minimum_positive_time
            * self.timescale_lower_factor,
            np.nextafter(0.0, 1.0),
        )

        timescale_upper = max(
            maximum_time
            * self.timescale_upper_factor,
            timescale_guess * 10.0,
            timescale_lower * 10.0,
        )

        timescale_guess = float(
            np.clip(
                timescale_guess,
                timescale_lower,
                timescale_upper,
            )
        )

        beta_guess = float(
            np.clip(
                beta_guess,
                self.beta_lower,
                self.beta_upper,
            )
        )

        amplitude_scale = max(
            abs(amplitude_guess),
            data_range,
            amplitude_tolerance,
        )

        if amplitude_guess > 0.0:
            amplitude_lower = 0.0
            amplitude_upper = max(
                amplitude_guess
                + self.amplitude_bound_factor
                * amplitude_scale,
                amplitude_scale,
            )
        else:
            amplitude_lower = min(
                amplitude_guess
                - self.amplitude_bound_factor
                * amplitude_scale,
                -amplitude_scale,
            )
            amplitude_upper = 0.0

        offset_margin = max(
            self.offset_bound_factor
            * amplitude_scale,
            data_range,
            amplitude_tolerance,
        )

        offset_lower = min(
            data_min - offset_margin,
            offset_guess - offset_margin,
        )

        offset_upper = max(
            data_max + offset_margin,
            offset_guess + offset_margin,
        )

        diagnostics = {
            "number_of_observations": int(time.size),
            "number_of_positive_times": int(
                positive_time.size
            ),
            "edge_count": int(edge_count),
            "early_level": early_level,
            "late_level": offset_guess,
            "amplitude_method": amplitude_method,
            "normalized_regression_points": int(
                regression_count
            ),
            "valid_regression_points": int(
                valid_count
            ),
            "regression_slope": regression_slope,
            "regression_intercept": regression_intercept,
            "data_minimum": data_min,
            "data_maximum": data_max,
            "data_range": data_range,
        }

        return InitializationResult(
            values={
                "amplitude": amplitude_guess,
                "timescale": timescale_guess,
                "stretching": beta_guess,
                "offset": offset_guess,
            },
            lower_bounds={
                "amplitude": amplitude_lower,
                "timescale": timescale_lower,
                "stretching": self.beta_lower,
                "offset": offset_lower,
            },
            upper_bounds={
                "amplitude": amplitude_upper,
                "timescale": timescale_upper,
                "stretching": self.beta_upper,
                "offset": offset_upper,
            },
            method=initialization_method,
            success=True,
            warnings=tuple(warnings),
            diagnostics=diagnostics,
        )