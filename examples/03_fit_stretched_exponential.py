import numpy as np

from funfit import (
    fit_stretched_exponential,
    stretched_exponential,
)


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

print(result.summary())

print("\nTrue parameters:")

for name, value in true_parameters.items():
    print(f"  {name}: {value}")