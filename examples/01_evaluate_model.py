import numpy as np

from funfit.models import (
    available_models,
    get_model,
)


time = np.logspace(
    -3,
    3,
    500,
)

model = get_model(
    "stretched_exponential"
)

parameters = {
    "amplitude": 1.5,
    "timescale": 10.0,
    "stretching": 0.75,
    "offset": 0.1,
}

prediction = model(
    time,
    **parameters,
)

print("Available FunFit models:")
print(available_models())

print("\nSelected model:")
print(model.display_name)

print("\nParameter names:")
print(model.parameter_names)

print("\nParameters:")
for name, value in parameters.items():
    print(f"{name}: {value}")

print("\nFirst five predictions:")
print(prediction[:5])

print("\nValue at t = 0:")
print(model.value_at_zero(parameters))

print("\nValue at t = tau:")
print(model.value_at_timescale(parameters))

print("\nLong-time asymptote:")
print(model.asymptote(parameters))