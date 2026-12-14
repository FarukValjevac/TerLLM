from importlib.metadata import version

from typer.testing import CliRunner

from terllm.cli import app

runner = CliRunner()


def test_version_comes_from_the_package_metadata():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output == f"terllm {version('terllm')}\n"


def test_no_arguments_shows_help():
    result = runner.invoke(app, [])
    assert result.exit_code == 2
    assert "Usage" in result.output
