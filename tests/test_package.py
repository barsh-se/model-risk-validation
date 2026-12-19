from importlib.metadata import version

from derivatives_validation import __version__


def test_package_version():
    assert version("model-risk-validation") == __version__
