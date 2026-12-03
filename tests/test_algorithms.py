
import pytest

from mealpy import DE, Optimizer

from mha.algorithms import AlgorithmRegistry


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
