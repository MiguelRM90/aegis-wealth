"""Smoke tests verifying package structure and hexagonal layer availability."""

from aegis_wealth import __version__, adapters, api, application, domain


def test_package_version_and_hexagonal_layers_exist() -> None:
    assert __version__ == "0.1.0"
    assert domain.__name__ == "aegis_wealth.domain"
    assert application.__name__ == "aegis_wealth.application"
    assert adapters.__name__ == "aegis_wealth.adapters"
    assert api.__name__ == "aegis_wealth.api"
