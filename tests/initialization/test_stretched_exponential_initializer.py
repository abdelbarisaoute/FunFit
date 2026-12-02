import numpy as np
import pytest

from funfit.initialization import (
    InitializationResult,
    StretchedExponentialInitializer,
)
from funfit.models import (
    StretchedExponential,
    stretched_exponential,
)


@pytest.fixture
def model() -> StretchedExponential:
    return StretchedExponential()


@pytest.fixture
def initializer() -> StretchedExponentialInitializer:
    return StretchedExponentialInitializer()


@pytest.fixture
def exact_data() -> tuple[np.ndarray, np.ndarray]:
    time = np.logspace(-3, 3, 600)

    observations = stretched_exponential(
        time=time,
        amplitude=2.5,
        timescale=10.0,
        stretching=0.8,
        offset=0.2,
    )

    return time, observations


def test_initializer_returns_initialization_result(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert isinstance(
        result,
        InitializationResult,
    )


def test_initializer_returns_all_model_parameters(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.parameter_names == (
        "amplitude",
        "timescale",
        "stretching",
        "offset",
    )


def test_initializer_estimates_positive_amplitude(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.value("amplitude") > 0.0


def test_initializer_estimates_positive_timescale(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.value("timescale") > 0.0


def test_initializer_estimates_positive_stretching(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.value("stretching") > 0.0


def test_initializer_guesses_are_inside_bounds(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    for name in result.parameter_names:
        lower, upper = result.bounds(name)
        value = result.value(name)

        assert lower <= value <= upper


def test_initializer_result_creates_parameter_set(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    parameters = result.create_parameter_set(model)

    assert parameters.names == model.parameter_names
    assert parameters.to_mapping() == result.values


def test_exact_data_produces_reasonable_timescale(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert np.isclose(
        result.value("timescale"),
        10.0,
        rtol=0.35,
    )


def test_exact_data_produces_reasonable_stretching(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert np.isclose(
        result.value("stretching"),
        0.8,
        rtol=0.35,
    )


def test_initializer_handles_noisy_data(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
) -> None:
    random_generator = np.random.default_rng(42)

    time = np.logspace(-3, 3, 600)

    clean = stretched_exponential(
        time=time,
        amplitude=2.5,
        timescale=10.0,
        stretching=0.8,
        offset=0.2,
    )

    observations = clean + random_generator.normal(
        loc=0.0,
        scale=0.02,
        size=time.size,
    )

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.success
    assert np.isfinite(
        tuple(result.values.values())
    ).all()


def test_initializer_sorts_unsorted_data(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    reversed_time = time[::-1]
    reversed_observations = observations[::-1]

    result = initializer.initialize(
        model,
        reversed_time,
        reversed_observations,
    )

    assert result.success

    assert any(
        "sorted" in warning
        for warning in result.warnings
    )


def test_initializer_removes_non_finite_pairs(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
    exact_data: tuple[np.ndarray, np.ndarray],
) -> None:
    time, observations = exact_data

    time = time.copy()
    observations = observations.copy()

    time[10] = np.nan
    observations[20] = np.inf

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.success

    assert any(
        "non-finite" in warning
        for warning in result.warnings
    )


def test_initializer_rejects_negative_time(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
) -> None:
    time = np.array(
        [-1.0, 0.1, 1.0, 10.0, 100.0, 1000.0]
    )

    observations = np.array(
        [2.5, 2.0, 1.5, 1.0, 0.5, 0.2]
    )

    with pytest.raises(
        ValueError,
        match="non-negative time",
    ):
        initializer.initialize(
            model,
            time,
            observations,
        )


def test_initializer_rejects_different_lengths(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
) -> None:
    with pytest.raises(
        ValueError,
        match="same number",
    ):
        initializer.initialize(
            model,
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0],
        )


def test_initializer_rejects_all_zero_time(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
) -> None:
    with pytest.raises(
        ValueError,
        match="strictly positive time",
    ):
        initializer.initialize(
            model,
            np.zeros(6),
            np.linspace(2.0, 0.2, 6),
        )


def test_initializer_rejects_flat_data(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
) -> None:
    time = np.logspace(-3, 3, 100)
    observations = np.ones_like(time)

    with pytest.raises(
        ValueError,
        match="measurable relaxation amplitude",
    ):
        initializer.initialize(
            model,
            time,
            observations,
        )


def test_initializer_rejects_wrong_model(
    initializer: StretchedExponentialInitializer,
) -> None:
    class UnrelatedModel:
        pass

    with pytest.raises(
        TypeError,
        match="requires a StretchedExponential",
    ):
        initializer.initialize(
            UnrelatedModel(),  # type: ignore[arg-type]
            np.arange(10.0),
            np.arange(10.0),
        )


def test_initializer_supports_negative_amplitude(
    initializer: StretchedExponentialInitializer,
    model: StretchedExponential,
) -> None:
    time = np.logspace(-3, 3, 600)

    observations = stretched_exponential(
        time=time,
        amplitude=-2.0,
        timescale=10.0,
        stretching=0.8,
        offset=3.0,
    )

    result = initializer.initialize(
        model,
        time,
        observations,
    )

    assert result.value("amplitude") < 0.0

    amplitude_lower, amplitude_upper = result.bounds(
        "amplitude"
    )

    assert amplitude_lower < 0.0
    assert amplitude_upper == 0.0


def test_initializer_configuration_validation() -> None:
    with pytest.raises(
        ValueError,
        match="edge_fraction",
    ):
        StretchedExponentialInitializer(
            edge_fraction=0.75
        )