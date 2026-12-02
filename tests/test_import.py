import funfit


def test_package_import() -> None:
    assert funfit is not None


def test_package_version() -> None:
    assert funfit.__version__ == "0.1.0"