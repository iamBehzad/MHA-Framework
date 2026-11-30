
import mha
import mealpy


def test_mha_package_import():
    assert mha.__version__ == "0.1.0"


def test_mealpy_version():
    assert mealpy.__version__ == "3.0.3"
