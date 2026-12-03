
from inspect import signature, Signature
from collections.abc import Mapping

from mealpy import Optimizer


class AlgorithmRegistry:
    """
    Explicit registry for Mealpy-compatible optimization algorithms.

    Algorithms must be registered before they can be retrieved or created.
    """

    def __init__(self):
        self._algorithms: dict[str, type[Optimizer]] = {}

    @staticmethod
    def _validate_name(name: str) -> str:
        """Validate and normalize an algorithm name."""

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Algorithm name must be a non-empty string.")

        return name.strip()

    @staticmethod
    def _get_constructor_signature(
        algorithm_class: type[Optimizer],
    ) -> Signature:
        """Return the effective constructor signature of an algorithm."""

        try:
            return signature(algorithm_class)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Cannot inspect the constructor signature of "
                f"'{algorithm_class.__name__}'."
            ) from exc

    def register(self, name: str, algorithm_class: type) -> None:
        """
        Register an optimizer class under a unique name.

        Parameters
        ----------
        name : str
            Unique identifier of the algorithm.
        algorithm_class : type
            A class inheriting from mealpy.Optimizer.
        """

        name = self._validate_name(name)

        if not isinstance(algorithm_class, type):
            raise TypeError("Algorithm must be registered using a class.")

        if not issubclass(algorithm_class, Optimizer):
            raise TypeError(
                "Algorithm class must inherit from mealpy.Optimizer."
            )

        if name in self._algorithms:
            raise ValueError(
                f"Algorithm '{name}' is already registered."
            )

        self._algorithms[name] = algorithm_class

    def get(self, name: str) -> type[Optimizer]:
        """Retrieve a registered optimizer class by name."""

        name = self._validate_name(name)

        try:
            return self._algorithms[name]
        except KeyError:
            raise KeyError(
                f"Algorithm '{name}' is not registered."
            ) from None

    def validate_parameters(
        self,
        name: str,
        parameters: Mapping | None = None,
    ) -> None:
        """
        Validate constructor arguments against the algorithm signature.

        This method checks structural compatibility only:
        - Unknown parameters are rejected unless **kwargs is supported.
        - Missing required parameters are rejected.
        - Positional-only parameters cannot be supplied through this API.

        Semantic validation remains the responsibility of the algorithm
        constructor.
        """

        algorithm_class = self.get(name)

        if parameters is None:
            parameters = {}

        if not isinstance(parameters, Mapping):
            raise TypeError("Algorithm parameters must be a mapping.")

        if not all(isinstance(key, str) for key in parameters):
            raise TypeError(
                "Algorithm parameter names must be strings."
            )

        constructor_signature = self._get_constructor_signature(
            algorithm_class
        )

        try:
            constructor_signature.bind(**dict(parameters))
        except TypeError as exc:
            raise TypeError(
                f"Invalid constructor parameters for algorithm "
                f"'{name}': {exc}"
            ) from exc

    def preflight(
        self,
        name: str,
        parameters: Mapping | None = None,
    ) -> Optimizer:
        """
        Perform a construction preflight and return a valid optimizer.

        The preflight:
        1. Resolves the registered algorithm.
        2. Validates constructor arguments.
        3. Constructs the optimizer.
        4. Verifies that the result is a Mealpy Optimizer instance.

        Constructor exceptions are propagated unchanged so that
        algorithm-specific validation errors remain visible.

        The returned optimizer can be reused by the caller.
        """

        algorithm_class = self.get(name)

        if parameters is None:
            parameters = {}

        self.validate_parameters(name, parameters)

        optimizer = algorithm_class(**dict(parameters))

        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                f"Registered algorithm '{name}' did not create "
                "a valid Mealpy Optimizer instance."
            )

        return optimizer

    def create(self, name: str, **kwargs) -> Optimizer:
        """
        Create an optimizer instance using its registered class.

        Constructor arguments are validated before construction.
        """

        return self.preflight(name, kwargs)

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered algorithm names in registration order."""

        return tuple(self._algorithms.keys())

    def __len__(self) -> int:
        return len(self._algorithms)
