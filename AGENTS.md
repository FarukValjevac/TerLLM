# AGENTS.md

TerLLM is a coding agent built with LangChain that runs on free LLM tiers (Gemini, OpenRouter `:free`) and fails over
between models when a limit is hit. The failover is LangChain middleware (`FreeTierFailover`). It is a proof of concept
built by a remote team to learn harness engineering. Read README.md for the why.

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
- One module per concern, and one way to do each thing (see the module map in docs/PLAN.md). Only `models.py`
  holds base URLs and builds chat models. Modules do not reach into each other for helpers.
- When a change does not fit the code as it is, restructure first. Don't add a second way of doing something.
- Use LangChain's own mechanisms before writing your own: middleware for retries, limits, approval and to-do lists;
  `context_schema` with `ToolRuntime` for run state.
- Agent instructions give a goal and rules, never numbered steps. Fixed order belongs in code.
- Handle exceptions only where something can be done about them. No defensive code for cases that cannot happen.
- Always `uv run`, never `python3` or `pip`.

## Rules

- One story, one branch, one pull request. Title prefixed with `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `ci:` or `chore:`, body with `Closes #<number>`.
- Tests never call a model or the network. Agents run on `GenericFakeChatModel`; HTTP is mocked with `respx`.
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

- `ChatOpenAI` needs `include_response_headers=True` (rate-limit headers in `response_metadata`) and `max_retries=0`
  (otherwise the SDK retries 429s and the middleware never sees `Retry-After`).
- OpenRouter can return an error inside an HTTP 200, at the top of the body or on a choice (`finish_reason: "error"`).
- OpenRouter model IDs contain `/`: split `provider/model` on the first `/` only.
- Gemini can answer a prompt that is too large with a 500 or 504, not a 400.
- `Retry-After` can be seconds or an HTTP date.
- OpenRouter's `X-RateLimit-Reset` is an epoch time: above 1e11 it is milliseconds, otherwise seconds.
- Gemini's daily limit resets at midnight Pacific; OpenRouter's free limit counts per UTC day.
