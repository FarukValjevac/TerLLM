# Plan: TerLLM v1

## The goal of v1

**A developer with a free Gemini key, a free OpenRouter key, or both, can work through a coding day with
`terllm ask`.** TerLLM uses the first model on their list, moves to the next one when a limit is actually hit, says
which model stopped and until when, and goes back to the first model once its limit expires. `terllm status` and
`terllm models` show what is happening and why.

v1 is done when:

- every story below is closed, with all its criteria ticked;
- a fresh clone passes `uv sync && uv run pytest` with no API key and no network;
- one real session of `terllm ask` with real keys fails over on a real limit and switches back afterwards;
- a new contributor can take a `good first issue` and ship it with `/story`, using only `CONTRIBUTING.md`.

The second half matters as much as the first: v1 is also the proof that the harness lets a remote team ship small,
reviewed changes without meeting.

## Stories

Each story is a GitHub issue labelled `User Story`, split into sub-issues of one pull request each. They are built in
order; each builds on the one before. Progress is on the [board](https://github.com/users/FarukValjevac/projects/15).

| Story | Outcome | Sub-issues |
| --- | --- | --- |
| [US-01](https://github.com/FarukValjevac/TerLLM/issues/1) | Contributors can clone, test and open a pull request on day one | #2 project, #3 CI and guardrail, #4 harness |
| [US-02](https://github.com/FarukValjevac/TerLLM/issues/5) | Users store their keys safely and choose their model order | #6 keys, #7 config, #8 no leaks |
| [US-03](https://github.com/FarukValjevac/TerLLM/issues/9) | TerLLM knows why a model failed and until when | #10 reset times, #11 failure classes, #12 catalogue |
| [US-04](https://github.com/FarukValjevac/TerLLM/issues/13) | Users get an answer even when a model runs out | #14 client, #15 state, #16 router, #17 `ask` |
| [US-05](https://github.com/FarukValjevac/TerLLM/issues/18) | Users see which models they have and which are limited | #19 `models`, #20 `status` |

The acceptance criteria live in the issues, not here, so there is one place to tick them.

## Decisions that shape the plan

- **The router is our own code on `httpx`, without LangChain in v1.** LangChain's `ChatOpenAI` hides response headers
  on success, treats OpenRouter's errors inside an HTTP 200 as answers, and retries 429s by itself, which swallows
  `Retry-After`. All three break routing. LangChain comes back after v1 as a wrapper around the router.
- **"Strongest" means first in the user's list.** TerLLM ships a default order; ranking models by measured quality
  needs evals and comes later.
- **No streaming in v1.** `ask` waits for the whole answer, so failover never happens halfway through a reply.
- **Free tiers only.** Gemini (AI Studio) and OpenRouter `:free` models. Paid keys as a fallback come after v1.
- **Privacy is visible.** Adding a Gemini key prints a warning that the free tier may use prompts for training.
- **Tests never call the network.** HTTP is mocked with `respx`, the clock is injected, and tests run in UTC.

## Modules

One module per concern, and one way to do each thing. A module does not reach into another for a helper.

| Module | Holds |
| --- | --- |
| `cli.py` | The `typer` commands. Wiring only, no logic. |
| `keys.py` | Reading and storing keys (keychain, then environment) and redaction. |
| `config.py` | Loading `config.json` and resolving the priority list. |
| `limits.py` | Pure functions: reset times and failure classes from a response. No I/O. |
| `catalog.py` | The models.dev catalogue and its daily cache. |
| `state.py` | Cooldowns and usage: atomic writes under a file lock, provider day boundaries. |
| `providers.py` | The only module with base URLs and an HTTP client. |
| `router.py` | Failover and switch-back. No HTTP and no files of its own: it gets the client, state and clock. |

## Out of scope for v1

`terllm serve`, the LangChain chat model, the LangGraph coding agent, evals and a ranking file, paid providers,
streaming, and Windows-specific testing.

## Open points

- **Default model order.** The built-in list needs real model IDs checked against both providers when US-02 starts;
  they change fast.
- **Gemini's limits are per project, not per key**, and not published. v1 trusts the 429s it receives and does not
  predict limits.
- **Type checking.** `ruff` alone for now; `pyright` or `mypy` can join CI later as a harness improvement.
