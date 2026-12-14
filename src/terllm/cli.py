import traceback
from importlib.metadata import version
from typing import Annotated

import typer

from terllm import keys

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False)


def run() -> None:
    """The `terllm` entry point: an unexpected error prints its traceback with keys redacted."""
    try:
        app()
    except Exception as error:
        typer.echo(keys.redact("".join(traceback.format_exception(error))), err=True)
        raise SystemExit(1) from None


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"terllm {version('terllm')}")
        raise typer.Exit()


@app.callback()
def main(
    _version: Annotated[
        bool,
        typer.Option("--version", callback=_print_version, is_eager=True, help="Show the version and exit."),
    ] = False,
) -> None:
    """A coding agent in your terminal that runs on free LLM tiers."""


key_app = typer.Typer(no_args_is_help=True, help="Store or remove API keys in the OS keychain.")
app.add_typer(key_app, name="key")


@key_app.command("set")
def key_set(provider: str) -> None:
    """Store a provider's API key in the OS keychain. The key is read with hidden input."""
    try:
        keys.check_provider(provider)
        if provider in keys.PRIVACY_WARNINGS:
            typer.echo(keys.PRIVACY_WARNINGS[provider], err=True)
        keys.store_key(provider, typer.prompt(f"{provider} API key", hide_input=True))
    except keys.KeysError as error:
        typer.echo(error, err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Stored the {provider} key in the OS keychain.")


@key_app.command("remove")
def key_remove(provider: str) -> None:
    """Remove a provider's API key from the OS keychain."""
    try:
        keys.delete_key(provider)
    except keys.KeysError as error:
        typer.echo(error, err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Removed the {provider} key from the OS keychain.")
