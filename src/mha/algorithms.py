
from mealpy import Optimizer


class AlgorithmRegistry:
    """
    Explicit registry for Mealpy-compatible optimization algorithms.

    Algorithms must be registered before they can be retrieved or created.
    """

    def __init__(self):
        self._algorithms = {}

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

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Algorithm name must be a non-empty string.")

        name = name.strip()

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

    def get(self, name: str) -> type:
        """
        Retrieve a registered optimizer class by name.
        """

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Algorithm name must be a non-empty string.")

        name = name.strip()

        try:
            return self._algorithms[name]
        except KeyError:
            raise KeyError(
                f"Algorithm '{name}' is not registered."
            ) from None

    def create(self, name: str, **kwargs) -> Optimizer:
        """
        Create an optimizer instance using its registered class.

        Constructor arguments are passed directly to the algorithm.
        """

        algorithm_class = self.get(name)
        optimizer = algorithm_class(**kwargs)

        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                f"Registered algorithm '{name}' did not create "
                "a valid Mealpy Optimizer instance."
            )

        return optimizer

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered algorithm names in registration order."""
        return tuple(self._algorithms.keys())

    def __len__(self) -> int:
        return len(self._algorithms)
