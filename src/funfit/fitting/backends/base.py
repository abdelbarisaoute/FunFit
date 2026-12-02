from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from funfit.models.base import BaseModel
from funfit.parameters import ParameterSet


FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class BackendResult:
    """
    Low-level result returned by an optimization backend.
    """

    optimized_parameters: ParameterSet
    covariance: FloatArray | None
    success: bool
    message: str
    number_of_evaluations: int | None = None
    warnings: tuple[str, ...] = ()


class BaseBackend(ABC):
    """
    Abstract interface for numerical optimization backends.
    """

    name: str

    @abstractmethod
    def optimize(
        self,
        model: BaseModel,
        x: ArrayLike,
        y: ArrayLike,
        parameters: ParameterSet,
        *,
        uncertainty: ArrayLike | None = None,
    ) -> BackendResult:
        """
        Optimize the free parameters of a model.
        """
        raise NotImplementedError