
import pytest

from mealpy import DE, Optimizer

from mha.algorithms import AlgorithmRegistry


class StrictDE(DE.OriginalDE):
    """Test optimizer with an explicit constructor signature."""

    def __init__(
        self,
        epoch: int,
        pop_size: int,
        mutation_factor: float = 0.5,
    ):
        super().__init__(
            epoch=epoch,
            pop_size=pop_size,
        )
        self.mutation_factor = mutation_factor


class CustomDE(DE.OriginalDE):
    """Test custom optimizer accepting additional keyword arguments."""

    def __init__(
        self,
        epoch: int = 100,
        pop_size: int = 50,
        **kwargs,
    ):
        super().__init__(
            epoch=epoch,
            pop_size=pop_size,
            **kwargs,
        )


class InvalidOptimizerOutput(DE.OriginalDE):
    """Test class whose construction does not return an Optimizer."""

    def __new__(cls, *args, **kwargs):
        return object()


def test_register_mealpy_algorithm():
    registry = AlgorithmRegistry()

    registry.register("OriginalDE", DE.OriginalDE)

    assert len(registry) == 1
    assert registry.get("OriginalDE") is DE.OriginalDE


def test_create_mealpy_algorithm():
    registry = AlgorithmRegistry()
    registry.register("OriginalDE", DE.OriginalDE)

    optimizer = registry.create(
        "OriginalDE",
        epoch=20,
        pop_size=10,
        wf=0.7,
        cr=0.9,
    )

    assert isinstance(optimizer, Optimizer)
    assert isinstance(optimizer, DE.OriginalDE)


def test_registered_names():
    registry = AlgorithmRegistry()

    registry.register("OriginalDE", DE.OriginalDE)
    registry.register("JADE", DE.JADE)

    assert registry.names == ("OriginalDE", "JADE")


def test_duplicate_registration_is_rejected():
    registry = AlgorithmRegistry()

    registry.register("OriginalDE", DE.OriginalDE)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("OriginalDE", DE.OriginalDE)


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_invalid_algorithm_name_is_rejected(name):
    registry = AlgorithmRegistry()

    with pytest.raises(ValueError):
        registry.register(name, DE.OriginalDE)


def test_non_class_registration_is_rejected():
    registry = AlgorithmRegistry()

    with pytest.raises(TypeError, match="using a class"):
        registry.register("OriginalDE", DE.OriginalDE())


def test_non_optimizer_class_is_rejected():
    registry = AlgorithmRegistry()

    with pytest.raises(TypeError, match="mealpy.Optimizer"):
        registry.register("InvalidAlgorithm", str)


def test_unregistered_algorithm_raises_error():
    registry = AlgorithmRegistry()

    with pytest.raises(KeyError, match="is not registered"):
        registry.get("UnknownAlgorithm")


def test_invalid_constructor_arguments_are_propagated():
    registry = AlgorithmRegistry()
    registry.register("OriginalDE", DE.OriginalDE)

    with pytest.raises(ValueError):
        registry.create(
            "OriginalDE",
            epoch=0,
            pop_size=10,
        )


def test_unknown_constructor_parameter_is_rejected():
    registry = AlgorithmRegistry()
    registry.register("StrictDE", StrictDE)

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        registry.validate_parameters(
            "StrictDE",
            {
                "epoch": 20,
                "pop_size": 10,
                "unknown_parameter": 0.5,
            },
        )


def test_missing_required_constructor_parameter_is_rejected():
    registry = AlgorithmRegistry()
    registry.register("StrictDE", StrictDE)

    with pytest.raises(TypeError, match="missing a required argument"):
        registry.validate_parameters(
            "StrictDE",
            {
                "epoch": 20,
            },
        )


def test_constructor_with_kwargs_accepts_additional_parameters():
    registry = AlgorithmRegistry()
    registry.register("CustomDE", CustomDE)

    registry.validate_parameters(
        "CustomDE",
        {
            "epoch": 20,
            "pop_size": 10,
            "wf": 0.7,
            "cr": 0.9,
        },
    )


def test_validate_parameters_rejects_non_mapping():
    registry = AlgorithmRegistry()
    registry.register("OriginalDE", DE.OriginalDE)

    with pytest.raises(TypeError, match="must be a mapping"):
        registry.validate_parameters(
            "OriginalDE",
            ["epoch", 20],
        )


def test_validate_parameters_rejects_non_string_keys():
    registry = AlgorithmRegistry()
    registry.register("OriginalDE", DE.OriginalDE)

    with pytest.raises(TypeError, match="must be strings"):
        registry.validate_parameters(
            "OriginalDE",
            {1: 20},
        )


def test_preflight_returns_valid_optimizer():
    registry = AlgorithmRegistry()
    registry.register("OriginalDE", DE.OriginalDE)

    optimizer = registry.preflight(
        "OriginalDE",
        {
            "epoch": 20,
            "pop_size": 10,
            "wf": 0.7,
            "cr": 0.9,
        },
    )

    assert isinstance(optimizer, Optimizer)
    assert isinstance(optimizer, DE.OriginalDE)


def test_preflight_propagates_semantic_constructor_errors():
    registry = AlgorithmRegistry()
    registry.register("OriginalDE", DE.OriginalDE)

    with pytest.raises(ValueError):
        registry.preflight(
            "OriginalDE",
            {
                "epoch": 0,
                "pop_size": 10,
            },
        )


def test_preflight_rejects_invalid_optimizer_output():
    registry = AlgorithmRegistry()
    registry.register("InvalidOutput", InvalidOptimizerOutput)

    with pytest.raises(TypeError, match="did not create"):
        registry.preflight(
            "InvalidOutput",
            {},
        )


def test_custom_mealpy_optimizer_can_be_registered_and_created():
    registry = AlgorithmRegistry()
    registry.register("CustomDE", CustomDE)

    optimizer = registry.create(
        "CustomDE",
        epoch=20,
        pop_size=10,
        wf=0.7,
        cr=0.9,
    )

    assert isinstance(optimizer, Optimizer)
    assert isinstance(optimizer, CustomDE)
