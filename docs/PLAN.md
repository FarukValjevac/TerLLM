# Plan

## The goal of v1

**A developer with a free Gemini key, a free OpenRouter key, or both, can ask a coding agent about their project and
keep getting answers all day.** `terllm ask` runs a LangChain agent that reads and searches the current folder. Every
model call goes through TerLLM's failover middleware: it uses the first model on the user's list, moves to the next
when a limit is actually hit, says which model stopped and until when, and goes back once the limit expires.
`terllm status` and `terllm models` show what is happening and why, and `terllm` on its own opens an interactive
session that remembers the conversation and lets the user pick the model with `/model`.

v1 is done when:

- every v1 story below is closed, with all its criteria ticked;
- a fresh clone passes `uv sync && uv run pytest` with no API key and no network;
- v0.1.0 installs with `brew install FarukValjevac/tap/terllm` and `uv tool install terllm` on macOS and Linux;
- one real session of `terllm ask` with real keys fails over on a real limit and switches back afterwards;
- a new contributor can take a `good first issue` and ship it with `/story`, using only `CONTRIBUTING.md`.

The last point matters as much as the others: v1 is also the proof that the development harness lets a remote team
ship small, reviewed changes without meeting.

## Stories

Each story is a GitHub issue labelled `User Story`, split into sub-issues of one pull request each. The acceptance
criteria live in the issues, so there is one place to tick them. Progress is on the
[board](https://github.com/users/FarukValjevac/projects/15).

### v1

| Story | Outcome | Sub-issues |
| --- | --- | --- |
| [US-01](https://github.com/FarukValjevac/TerLLM/issues/1) | Contributors can clone, test and open a pull request on day one | #2 project, #3 CI and guardrail, #4 agent roles and `/story` |
| [US-02](https://github.com/FarukValjevac/TerLLM/issues/5) | Users store their keys safely and choose their model order | #6 keys, #7 config, #8 no leaks |
| [US-03](https://github.com/FarukValjevac/TerLLM/issues/9) | TerLLM knows why a model failed and until when | #10 reset times, #11 failure classes, #12 catalogue |
| [US-04](https://github.com/FarukValjevac/TerLLM/issues/13) | Users get an answer even when a model runs out | #14 chat models, #15 state, #16 failover middleware, #17 `ask` |
| [US-05](https://github.com/FarukValjevac/TerLLM/issues/18) | Users see which models they have and which are limited | #19 `models`, #20 `status` |
| [US-06](https://github.com/FarukValjevac/TerLLM/issues/23) | The agent reads and searches your code | #24 read and search tools, #25 tools and limits |
| [US-09](https://github.com/FarukValjevac/TerLLM/issues/75) | Users chat with TerLLM in an interactive session | #76 session, #77 slash commands and `/model`, #78 model in use |
| [US-08](https://github.com/FarukValjevac/TerLLM/issues/30) | Users install TerLLM with Homebrew or uv | #31 release pull request, #32 PyPI, #33 Homebrew formula |

### v2

| Story | Outcome | Sub-issues |
| --- | --- | --- |
| [US-07](https://github.com/FarukValjevac/TerLLM/issues/26) | The agent changes your code with your approval | #27 edit and shell behind approval, #28 to-do list, #29 approvals in the session |

Candidates after that: subagents for larger tasks, `terllm serve` as an OpenAI-compatible endpoint, evals that rank
the free models on coding tasks, and paid keys as a last fallback.

## When contributors join

US-01 is built by the maintainer: until the project skeleton, CI and the harness exist, there is nothing to work in and
nothing that protects `main`. Once US-01 is merged, every sub-issue labelled `contributions welcome` is open; the
easiest also carry `good first issue`. A finished product is not needed first: the small, testable sub-issues are the
product being built together.

## Decisions that shape the plan

- **TerLLM is a LangChain agent, and failover is middleware.** The agent is built with `create_agent`. Failover is
  `FreeTierFailover`, an `AgentMiddleware` that wraps every model call (`wrap_model_call`). LangChain's own
  `ModelFallbackMiddleware` switches models but has no cooldowns, no reset times and no switch-back; that gap is what
  TerLLM adds.
- **Use the framework before writing our own.** Retries, call limits, human approval and to-do lists come from
  LangChain's middleware. A sub-issue that needs one of these checks the built-in first.
- **A question costs at most 15 model calls of its own (30 in the session) and 15 per subagent**, with at most 3
  `task` calls per question, so 60 in all (75 in the session). The last allowed call answers without tools.
- **`ChatOpenAI` is configured so the middleware sees everything.** `include_response_headers=True` puts the rate-limit
  headers in `response_metadata`; `max_retries=0` lets a 429 reach the middleware with its `Retry-After` instead of
  being retried by the SDK. OpenRouter's errors inside an HTTP 200 are checked by TerLLM itself.
- **The parsing stays plain Python.** Reset times and failure classes (`limits.py`) and the state file know nothing
  about LangChain, so they are easy to test and to reuse.
- **"Strongest" means first in the user's list.** TerLLM ships a default order, and it comes from the evals: most
  tasks passed first, then fewer model calls. A test fails when `DEFAULT_PRIORITY` disagrees with
  `evals/results.json`.
- **`ask` does not stream.** It waits for the whole answer, so failover never happens halfway through it. The
  session streams its answers; a model that fails after its first chunk is not replaced, the answer stops there.
- **Free tiers only.** Gemini (AI Studio) and OpenRouter `:free` models. Paid keys as a fallback come later.
- **Privacy is visible.** Adding a Gemini key prints a warning that the free tier may use prompts for training.
- **Agent instructions state a goal and rules, never a step-by-step script.** If steps must happen in a fixed order,
  they are code.
- **Tests never call a model or the network.** Agents run on fake chat models (`GenericFakeChatModel`), HTTP clients
  and the clock are injected, HTTP is answered by `httpx2.MockTransport`, and tests run in UTC.
- **Releases follow pq-readiness.** release-please keeps one release pull request; publishing its draft release puts
  the version on PyPI (trusted publishing, no token) and updates `Formula/terllm.rb` in the existing
  [homebrew-tap](https://github.com/FarukValjevac/homebrew-tap). macOS and Linux only. The maintainer, or an
  agent working for them, merges the release pull request and publishes once the review and every check have passed.
  The first release, v0.1.0, comes once US-04 and US-05 are done: before that,
  there is nothing worth installing.

## Modules

One module per concern, and one way to do each thing. A module does not reach into another for a helper.

| Module | Holds |
| --- | --- |
| `cli.py` | The `typer` commands. Wiring only, no logic. |
| `keys.py` | Reading and storing keys (keychain, then environment), redaction, and escaping text for the terminal. |
| `config.py` | Loading `config.json` and resolving the priority list. |
| `limits.py` | Pure functions: reset times and failure classes from status, headers and body. No I/O, no LangChain. |
| `catalog.py` | The models.dev catalogue and its daily cache. |
| `files.py` | The one atomic file write (temporary file, then rename): the cache, the state file and the agent's edits. |
| `state.py` | Cooldowns and usage: atomic writes under a file lock, provider day boundaries. |
| `models.py` | The only module with base URLs: one `ChatOpenAI` per provider model, and each provider's model list. |
| `middleware.py` | `FreeTierFailover` and any other middleware of our own. |
| `report.py` | What `terllm models` and `terllm status` show, as text or JSON, for the commands and the session. |
| `tools.py` | Every tool the agent can call, but `task`. |
| `agent.py` | `create_agent` with its model, tools, middleware and instructions, and `task`, which builds a subagent (read-only but in the session). |
| `session.py` | The interactive session: the prompt loop, its conversation on a SQLite checkpointer thread per folder, and its output. |
| `serve.py` | `terllm serve`: the OpenAI-compatible chat completions endpoint on 127.0.0.1, over the agent without tools. |

## Out of scope for v1

`terllm serve`, evals and a ranking file, paid providers, streaming, and Windows (no package, no CI job). Edits and
shell commands belong to US-07 (v2) and are built alongside: the tools exist behind approval, the session turns them
on with #29, `ask` never gets them, and v1 is done without them.

## Open points

- **Default model order.** `DEFAULT_PRIORITY` in `config.py` was checked against both providers on 2026-12-14; the
  IDs change fast. The [default model catalogue workflow](../.github/workflows/default-models.yml) checks them weekly
  and on the release pull request. Run it locally with `uv run python -m terllm.check_defaults`.
- **Gemini's limits are per project, not per key**, and not published. v1 trusts the 429s it receives and does not
  predict limits.
- **LangChain moves fast.** Pin the versions in `uv.lock` and check the middleware API against the current docs when a
  story starts.
- **Type checking.** `ruff` alone for now; `pyright` or `mypy` can join CI later as a harness improvement.
