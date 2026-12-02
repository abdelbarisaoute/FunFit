import numpy as np

from funfit import (
    fit_stretched_exponential,
    stretched_exponential,
)


def test_stretched_exponential_fit_recovers_parameters() -> None:
    random_generator = np.random.default_rng(42)

    time = np.logspace(
        -3,
        3,
        600,
    )

    true_parameters = {
        "amplitude": 2.5,
        "timescale": 10.0,
        "stretching": 0.8,
        "offset": 0.2,
    }

    clean_observations = stretched_exponential(
        time=time,
        **true_parameters,
    )

    observations = (
        clean_observations
        + random_generator.normal(
            loc=0.0,
            scale=0.02,
            size=time.size,
        )
    )

    result = fit_stretched_exponential(
        time,
        observations,
    )

    assert result.success

    assert np.isclose(
        result.parameter_values["amplitude"],
        true_parameters["amplitude"],
        rtol=0.05,
        atol=0.05,
    )

    assert np.isclose(
        result.parameter_values["timescale"],
        true_parameters["timescale"],
        rtol=0.10,
    )

    assert np.isclose(
        result.parameter_values["stretching"],
        true_parameters["stretching"],
        rtol=0.10,
    )

    assert np.isclose(
        result.parameter_values["offset"],
        true_parameters["offset"],
        atol=0.05,
    )

    assert result.rmse < 0.05
    assert result.predicted.shape == time.shape
    assert result.raw_residuals.shape == time.shape