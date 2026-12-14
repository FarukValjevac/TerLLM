# AGENTS.md

TerLLM is a terminal tool that runs coding work on free cloud LLM tiers, with automatic failover between models. It is
a proof of concept built by a remote team to learn harness engineering. Read README.md for the why.

## Status

Planning. No Python code yet. The v1 goal, the decisions and the module map are in docs/PLAN.md; the stories and
their acceptance criteria are GitHub issues labelled `User Story`, split into sub-issues labelled `Issue`.

## Commands (once the project exists)

```sh
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
```

## Code standards

- Keep it simple. Comments only when the code cannot say it.
- One module per concern, and one way to do each thing (see the module map in docs/PLAN.md). Only `providers.py`
  holds base URLs and opens an HTTP client. Modules do not reach into each other for helpers.
- When a change does not fit the code as it is, restructure first. Don't add a second way of doing something.
- Handle exceptions only where something can be done about them. No defensive code for cases that cannot happen.
- Always `uv run`, never `python3` or `pip`.

## Rules

- One story, one branch, one pull request. Title prefixed with `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `ci:` or `chore:`, body with `Closes #<number>`.
- Tests never call the network. Mock HTTP with `respx` or `httpx.MockTransport`.
- Inject the clock and the HTTP client. Tests run in UTC with a fixed clock.
- Keys come from the OS keychain (`keyring`), then environment variables. Never write a key to output, errors, logs,
  config, state or fixtures.
- State file writes are atomic.
- Don't lower a check, skip a test or loosen a lint rule to get CI green.
- Green checks are not a review. Before opening a pull request, read the diff against these standards.
- Never `git commit --no-verify`.
- Keep Markdown short. Code over documents.
- Only the maintainer tags or releases.

## Traps

- OpenRouter can return an error inside an HTTP 200, at the top of the body or on a choice (`finish_reason: "error"`).
- OpenRouter model IDs contain `/`: split `provider/model` on the first `/` only.
- Gemini can answer a prompt that is too large with a 500 or 504, not a 400.
- `Retry-After` can be seconds or an HTTP date.
- OpenRouter's `X-RateLimit-Reset` is an epoch time: above 1e11 it is milliseconds, otherwise seconds.
- Gemini's daily limit resets at midnight Pacific; OpenRouter's free limit counts per UTC day.
