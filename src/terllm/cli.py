import sys
import traceback
from contextlib import closing, suppress
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.output import create_output

from terllm import agent, keys, report, serve
from terllm.catalog import load_catalog
from terllm.config import ConfigError, load_config
from terllm.middleware import NoModelAvailable
from terllm.models import chat_model, http_client
from terllm.session import Session, database_path, open_checkpointer
from terllm.state import State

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

    Without a command, start an interactive session that remembers the conversation and edits files or runs commands
    only after a yes: /help lists its commands, /model picks or pins a model, Ctrl-C cancels an answer, Ctrl-D or
    /exit leaves. Without a terminal, show this help.
    """
    if ctx.invoked_subcommand is not None:
        return
    if not _is_terminal():
        typer.echo(ctx.get_help())
        raise typer.Exit(2)
    try:
        config = load_config()
        models = config.models()
    except ConfigError as error:
        _error(error)
        raise typer.Exit(1) from None
    state = State()
    root = Path.cwd()
    checkpointer = open_checkpointer(database_path(), _clock())
    with closing(checkpointer.conn), http_client() as client:
        catalog = load_catalog(client, _clock())
        build = partial(
            agent.build_agent,
            chat_model=lambda model: chat_model(model, client),
            state=state,
            catalog=catalog,
            clock=_clock,
            root=root,
            paid=config.paid,
        )
        Session(
            models,
            build,
            create_output(),
            statuses=lambda models: state.status(models, _clock()),
            providers=lambda notify: report.list_providers(client, catalog, _clock(), notify),
            root=root,
            checkpointer=checkpointer,
        ).run(PromptSession())


def _clock() -> datetime:
    return datetime.now(UTC)


def _notify(line: str) -> None:
    typer.echo(keys.shown(line), err=True)


def _error(error: Exception) -> None:
    """Print `error` on stderr line by line, each line through `keys.shown`."""
    for line in str(error).split("\n"):
        _notify(line)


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
        config = load_config()
        with http_client() as client:
            answer = agent.ask(
                prompt,
                config.models(),
                lambda model: chat_model(model, client),
                State(),
                load_catalog(client, _clock()),
                _clock,
                _notify,
                Path.cwd(),
                config.paid,
            )
    except (ConfigError, keys.KeysError) as error:
        _error(error)
        raise typer.Exit(1) from None
    except NoModelAvailable as error:
        _error(error)
        raise typer.Exit(3) from None
    except agent.CallLimitReached as error:
        _error(error)
        raise typer.Exit(4) from None
    typer.echo(answer)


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
        providers = report.list_providers(client, catalog, now, _notify)
    typer.echo(report.models_json(providers, catalog) if as_json else report.models_table(providers))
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
        _error(error)
        raise typer.Exit(1) from None
    typer.echo(f"Stored the {provider} key in the OS keychain.")


@key_app.command("remove")
def key_remove(provider: str) -> None:
    """Remove a provider's API key from the OS keychain."""
    try:
        keys.delete_key(provider)
    except keys.KeysError as error:
        _error(error)
        raise typer.Exit(1) from None
    typer.echo(f"Removed the {provider} key from the OS keychain.")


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
        _error(error)
        raise typer.Exit(1) from None
    typer.echo(report.status_json(statuses) if as_json else report.status_table(statuses))


@app.command("serve")
def serve_command(
    port: Annotated[int, typer.Option(help="The port on 127.0.0.1; 0 picks a free one.")] = 8765,
) -> None:
    """Serve an OpenAI-compatible API on 127.0.0.1 only: POST /v1/chat/completions answers through your model order
    with failover, GET /v1/models lists it. No streaming and no client tools yet. Notices go to stderr; Ctrl-C stops.

    Exit codes: 0 stopped, 1 an invalid config or the port is taken.
    """
    try:
        config = load_config()
        models = config.models()
    except ConfigError as error:
        _error(error)
        raise typer.Exit(1) from None
    with http_client() as client:
        catalog = load_catalog(client, _clock())
        try:
            server = serve.make_server(
                port, models, lambda model: chat_model(model, client), State(), catalog, _clock, _notify, config.paid
            )
        except OSError as error:
            _error(error)
            raise typer.Exit(1) from None
        with server:
            _notify(f"Serving on http://{serve.HOST}:{server.server_port}/v1; Ctrl-C stops.")
            with suppress(KeyboardInterrupt):
                server.serve_forever()
