from __future__ import annotations

from collections.abc import Iterator
from typing import TypeVar

from funfit.models.base import BaseModel


ModelType = TypeVar(
    "ModelType",
    bound=type[BaseModel],
)


_MODEL_REGISTRY: dict[str, type[BaseModel]] = {}


def register_model(
    model_class: ModelType,
) -> ModelType:
    """
    Register a FunFit model class.

    This function is intended to be used as a class decorator.

    Examples
    --------
    A model class can be registered with:

        @register_model
        class ExampleModel(BaseModel):
            ...

    Parameters
    ----------
    model_class:
        Model class to register.

    Returns
    -------
    type[BaseModel]
        The original model class, unchanged.

    Raises
    ------
    TypeError
        If the supplied object is not a BaseModel subclass.

    ValueError
        If the model has an invalid name or if another model has already
        been registered under the same name.
    """
    if not isinstance(model_class, type):
        raise TypeError(
            "Only model classes can be registered."
        )

    if not issubclass(model_class, BaseModel):
        raise TypeError(
            "Only subclasses of BaseModel can be registered."
        )

    model_name = getattr(model_class, "name", None)

    if not isinstance(model_name, str):
        raise TypeError(
            "A registered model must define its name as a string."
        )

    if not model_name:
        raise ValueError(
            "A registered model must have a non-empty name."
        )

    if not model_name.isidentifier():
        raise ValueError(
            f"Model name {model_name!r} is not a valid "
            "Python identifier."
        )

    if model_name in _MODEL_REGISTRY:
        registered_class = _MODEL_REGISTRY[model_name]

        if registered_class is model_class:
            return model_class

        raise ValueError(
            f"A model named {model_name!r} is already registered "
            f"by {registered_class.__name__!r}."
        )

    _MODEL_REGISTRY[model_name] = model_class

    return model_class


def get_model_class(
    name: str,
) -> type[BaseModel]:
    """
    Return a registered model class.

    Parameters
    ----------
    name:
        Unique registered model name.

    Returns
    -------
    type[BaseModel]
        Registered model class.

    Raises
    ------
    KeyError
        If no model has been registered under the supplied name.
    """
    try:
        return _MODEL_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(available_models())

        if not available:
            available = "none"

        raise KeyError(
            f"Unknown model {name!r}. "
            f"Available models: {available}."
        ) from error


def get_model(
    name: str,
) -> BaseModel:
    """
    Construct and return a registered model.

    Parameters
    ----------
    name:
        Unique registered model name.

    Returns
    -------
    BaseModel
        New instance of the requested model.
    """
    model_class = get_model_class(name)

    return model_class()


def available_models() -> tuple[str, ...]:
    """
    Return the names of all registered models.

    Model names are returned in alphabetical order.
    """
    return tuple(sorted(_MODEL_REGISTRY))


def is_model_registered(
    name: str,
) -> bool:
    """
    Return whether a model name is registered.
    """
    return name in _MODEL_REGISTRY


def iter_model_classes() -> Iterator[type[BaseModel]]:
    """
    Iterate over registered model classes alphabetically.
    """
    for name in available_models():
        yield _MODEL_REGISTRY[name]