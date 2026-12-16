import json
import sys
import traceback
from datetime import UTC, datetime, tzinfo
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import httpx2
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.output import create_output

from terllm import agent, keys
from terllm.catalog import Catalog, load_catalog
from terllm.config import ConfigError, ModelId, load_config
from terllm.middleware import NoModelAvailable
from terllm.models import BASE_URLS, ListError, chat_model, http_client, list_models
from terllm.session import Session
from terllm.state import ModelStatus, State

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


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


def _is_terminal() -> bool:
    return sys.stdin.isatty()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    _version: Annotated[
        bool,
        typer.Option("--version", callback=_print_version, is_eager=True, help="Show the version and exit."),
    ] = False,
) -> None:
    """A coding agent in your terminal that runs on free LLM tiers.

    Without a command, start an interactive session that remembers the conversation: Ctrl-C cancels an answer,
    Ctrl-D or /exit leaves. Without a terminal, show this help.
    """
    if ctx.invoked_subcommand is not None:
        return
    if not _is_terminal():
        typer.echo(ctx.get_help())
        raise typer.Exit(2)
    try:
        models = load_config().models()
    except ConfigError as error:
        typer.echo(error, err=True)
        raise typer.Exit(1) from None
    with http_client() as client:
        build = partial(
            agent.build_agent,
            chat_model=lambda model: chat_model(model, client),
            state=State(),
            catalog=load_catalog(client, _clock()),
            clock=_clock,
            root=Path.cwd(),
        )
        Session(models, build, create_output()).run(PromptSession())


def _clock() -> datetime:
    return datetime.now(UTC)


def _notify(line: str) -> None:
    typer.echo(line, err=True)


def _table(rows: list[tuple[str, ...]]) -> str:
    """Plain text with left-aligned columns two spaces apart; the first row is the header."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows
    )


@app.command()
def ask(
    prompt: Annotated[str | None, typer.Argument(help="The question; read from stdin when missing or '-'.")] = None,
) -> None:
    """Ask the agent about the current folder, which it reads and searches. The answer goes to stdout; notices about
    models and one line per tool call go to stderr.

    Exit codes: 0 answered, 1 no key or an invalid config, 2 no question, 3 no model available right now, 4 stopped
    at a call limit.
    """
    if prompt is None or prompt == "-":
        prompt = typer.get_text_stream("stdin").read()
    if not prompt.strip():
        raise typer.BadParameter("The question is empty.", param_hint="PROMPT")
    try:
        models = load_config().models()
        with http_client() as client:
            answer = agent.ask(
                prompt,
                models,
                lambda model: chat_model(model, client),
                State(),
                load_catalog(client, _clock()),
                _clock,
                _notify,
                Path.cwd(),
            )
    except (ConfigError, keys.KeysError) as error:
        typer.echo(error, err=True)
        raise typer.Exit(1) from None
    except NoModelAvailable as error:
        typer.echo(error, err=True)
        raise typer.Exit(3) from None
    except agent.CallLimitReached as error:
        typer.echo(error, err=True)
        raise typer.Exit(4) from None
    typer.echo(answer)


def _provider(provider: str, client: httpx2.Client, catalog: Catalog) -> dict:
    try:
        found = list_models(provider, client)
    except keys.KeysError:
        return {"provider": provider, "status": "no key", "models": []}
    except ListError as error:
        _notify(f"{provider}: could not list models: {error}")
        return {"provider": provider, "status": "failed", "models": []}
    return {"provider": provider, "status": "ok", "models": [_model(model, catalog) for model in found]}


def _model(model: ModelId, catalog: Catalog) -> dict:
    info = catalog.lookup(model)
    return {
        "id": str(model),
        "context": info.context if info else None,
        "tool_call": info.tool_call if info else None,
    }


def _cell(value: int | bool | None) -> str:
    if value is None:
        return "?"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _model_rows(providers: list[dict]) -> list[tuple[str, ...]]:
    rows = [("MODEL", "CONTEXT", "TOOLS")]
    for entry in providers:
        rows += [(model["id"], _cell(model["context"]), _cell(model["tool_call"])) for model in entry["models"]]
        if not entry["models"]:
            rows.append((entry["provider"], "no models" if entry["status"] == "ok" else entry["status"], ""))
    return rows


@app.command("models")
def models_command(
    as_json: Annotated[bool, typer.Option("--json", help="Print the same data as JSON.")] = False,
) -> None:
    """List the models your keys give access to (OpenRouter: only `:free`), with context size and tool support.

    Context size and tool support come from the models.dev catalogue; `?` means it does not know. Problems go to
    stderr. Exit codes: 0 when at least one provider listed its models, 1 otherwise.
    """
    now = _clock()
    with http_client() as client:
        catalog = load_catalog(client, now)
        providers = [_provider(provider, client, catalog) for provider in BASE_URLS]
    if catalog.fetched_at is None:
        _notify("The models.dev catalogue could not be loaded: context size and tool support are unknown.")
    elif catalog.is_stale(now):
        fetched_at = catalog.fetched_at.astimezone(UTC)
        _notify(f"The models.dev catalogue could not be refreshed: it is from {fetched_at:%Y-%m-%d %H:%M} UTC.")
    if as_json:
        fetched = catalog.fetched_at.isoformat() if catalog.fetched_at else None
        typer.echo(json.dumps({"catalogue_fetched_at": fetched, "providers": providers}, indent=2))
    else:
        typer.echo(_table(_model_rows(providers)))
    if all(entry["status"] != "ok" for entry in providers):
        raise typer.Exit(1)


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


def _local_zone() -> tzinfo | None:
    """The zone `status` shows times in; None is the system's local zone."""
    return None


def _until(status: ModelStatus) -> str:
    if status.cooldown is None:
        return "-"
    until = status.cooldown.until.astimezone(_local_zone())
    return f"{until:%Y-%m-%d %H:%M:%S %Z}" + (" (estimated)" if status.cooldown.is_estimate else "")


def _status_json(status: ModelStatus) -> dict[str, object]:
    cooldown = status.cooldown
    return {
        "model": str(status.model),
        "available": cooldown is None,
        "until": cooldown.until.astimezone(UTC).isoformat() if cooldown else None,
        "is_estimate": cooldown.is_estimate if cooldown else None,
        "failure": str(cooldown.kind) if cooldown else None,
        "requests_today": status.requests_today,
    }


@app.command()
def status(
    as_json: Annotated[bool, typer.Option("--json", help="Print the same data as JSON, times in UTC.")] = False,
) -> None:
    """Show each model in priority order: available or limited, until when in local time, and requests today.

    Reads the config and the state file only: no network, no writes.
    """
    try:
        statuses = State().status(load_config().models(), _clock())
    except ConfigError as error:
        typer.echo(error, err=True)
        raise typer.Exit(1) from None
    if as_json:
        typer.echo(json.dumps([_status_json(s) for s in statuses], indent=2))
        return
    rows = [("MODEL", "STATUS", "UNTIL", "FAILURE", "REQUESTS TODAY")] + [
        (
            str(s.model),
            "available" if s.cooldown is None else "limited",
            _until(s),
            str(s.cooldown.kind) if s.cooldown else "-",
            str(s.requests_today),
        )
        for s in statuses
    ]
    typer.echo(_table(rows))
