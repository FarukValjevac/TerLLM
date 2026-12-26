# AGENTS.md

TerLLM is a coding agent built with LangChain that runs on free LLM tiers (Gemini, OpenRouter `:free`) and fails over
between models when a limit is hit. The failover is LangChain middleware (`FreeTierFailover`). It is a proof of concept
built by a remote team to learn harness engineering. Read README.md for the why.

## Status

Early. The project skeleton, CI, harness, failover, `terllm ask`, `terllm status`, `terllm models`, `terllm key` and
the session (`terllm`) with its slash commands (`/model` picks or pins a model) work; the agent reads and searches the
folder it was started in, within call limits, and in the session edits files and runs commands after a yes for
each. `terllm serve` answers OpenAI-style chat completions on 127.0.0.1 with the same failover. The v1 goal, the
decisions and the module map are in docs/PLAN.md; the stories and their acceptance criteria are GitHub issues labelled
`User Story`, split into sub-issues labelled `Issue`.

## Commands

```sh
uv sync                      # install Python 3.13 and every dependency from uv.lock
uv run ruff check            # lint, same as CI
uv run ruff format --check   # formatting; `uv run ruff format` fixes it
uv run pyright               # type check src/, same as CI
uv run pytest                # all tests, offline; any network access fails
uv run terllm --version
```

## Layout

- `src/terllm/`: the package; `cli.py` is the `terllm` command. New modules follow the map in docs/PLAN.md.
- `tests/`: `conftest.py` blocks the network and sets UTC for every test.
- `.claude/agents/`: `implementer` builds a sub-issue, `reviewer` reviews it read-only. `.claude/commands/story.md`
  is `/story`.
- `.github/workflows/`: `ci.yml` (job `check`) and `pr-guardrail.yml` (job `title-and-issue`), both required on
  `main`; `dependency-review.yml` fails a pull request that adds a vulnerable dependency (not required, because
  release pull requests do not run it; never merge while it is red).
- `approval.yml` and `merge.yml`: a pull request merges by itself once the maintainer approved it and its checks are
  green, except one that changes a workflow.
- `release-please-config.json`, `.release-please-manifest.json`, `release-please.yml`: the release pull request.
  Merging it starts `release.yml`, which publishes to PyPI with trusted publishing (no token) and to Homebrew. Never
  edit the version or `CHANGELOG.md` by hand, and never push a tag. Who releases, and when: "Releases" in
  CONTRIBUTING.md.
- `.github/dependabot.yml`: one grouped pull request a month for Python packages and one for GitHub Actions. Add
  dependencies with `uv add`.
- `remove-claude-traces.yml` strips attribution lines from new and edited issue, pull request, comment and review texts;
  `.claude/settings.json` keeps them out of commits and pull requests.
- `evals/`: coding tasks and `run.py`, which scores real models on them by hand (see CONTRIBUTING.md); never in
  tests or CI.
- `docs/LEARNINGS.md`: what went wrong and the rule that now prevents it.

## Code standards

- Keep it simple. Comments only when the code cannot say it.
- One module per concern, and one way to do each thing (see the module map in docs/PLAN.md). Only `models.py`
  holds base URLs and builds chat models. Modules do not reach into each other for helpers.
- When a change does not fit the code as it is, restructure first. Don't add a second way of doing something.
- Use LangChain's own mechanisms before writing your own: middleware for retries, limits, approval and to-do lists;
  `context_schema` with `ToolRuntime` for run state.
- TerLLM's own agent instructions (the prompts in `src/`) give a goal and rules, never numbered steps. Fixed order
  belongs in code. Workflows for the development harness, such as `/story`, may be ordered steps.
- Handle exceptions only where something can be done about them. No defensive code for cases that cannot happen.
- Always `uv run`, never `python3` or `pip`.

## Rules

- One sub-issue, one branch, one pull request. Title prefixed with `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `ci:` or `chore:`, body with `Closes #<number>`.
- Tests never call a model or the network. Agents run on `GenericFakeChatModel`; HTTP clients are injected and tests
  answer them with `httpx2.MockTransport` (the `serve` fixture).
- Inject the clock and the HTTP client. Tests run in UTC with a fixed clock.
- Keys come from the OS keychain (`keyring`), then environment variables. Never write a key to output, errors, logs,
  config, state or fixtures. An error or log message that can hold a request or response goes through
  `keys.redact`; a new command joins the table in `tests/test_leaks.py`. Everything shown on the terminal except `ask`
  answers and JSON output (notices, errors, tables, changes to approve, session answers) goes through `keys.shown`, one
  line at a time, a streamed session answer in whole words (cut at a space or tab) so a key is never split; the one
  exception is the redacted traceback `cli.run` prints on a crash.
- Files TerLLM keeps (the state file, the catalogue cache) and the files the agent edits are written with
  `files.write_atomic`; the state file only under its lock. The session's conversations are the exception: SQLite
  writes them, in the file `session.open_checkpointer` creates 0600 (tests keep it under `tmp_path`).
- Tools that change something (`tools.change_tools`) are only given behind `HumanInTheLoopMiddleware`
  (`build_agent(..., can_change=True)` with a checkpointer), and only those agents keep a to-do list
  (`TodoListMiddleware`); `ask` cannot ask, so it only reads.
- Don't lower a check, skip a test or loosen a lint rule to get CI green.
- Green checks are not a review. Before opening a pull request, read the diff against these standards.
- Never `git commit --no-verify`.
- Keep Markdown short. Code over documents.
- Before an agent merges a pull request or asks for the maintainer's review, it posts the review that was done as a
  pull request review of type "comment". It starts with "Automated review", then gives the actual findings and what was
  fixed, or says that nothing was found. Never word it as if a person had reviewed the code, and never post a review
  that did not happen.
- The maintainer's agents merge their own pull requests and the release pull request once reviewed and green; a
  contributor's needs the maintainer's approval.

## Traps

- `ChatOpenAI` needs `include_response_headers=True` (rate-limit headers in `response_metadata`) and `max_retries=0`
  (otherwise the SDK retries 429s and the middleware never sees `Retry-After`).
- OpenRouter can return an error inside an HTTP 200, at the top of the body or on a choice (`finish_reason: "error"`).
- The OpenAI SDK sends with `httpx2`, not `httpx`, so `respx` cannot see its requests. TerLLM uses `httpx2` only.
- OpenRouter model IDs contain `/`: split `provider/model` on the first `/` only.
- Gemini can answer a prompt that is too large with a 500 or 504, not a 400.
- `Retry-After` can be seconds or an HTTP date.
- OpenRouter's `X-RateLimit-Reset` is an epoch time: above 1e11 it is milliseconds, otherwise seconds.
- Gemini's daily limit resets at midnight Pacific; OpenRouter's free limit counts per UTC day.
