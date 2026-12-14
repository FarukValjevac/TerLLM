# Plan

Stories for the first version. Each story is one branch and one pull request. The maintainer approves a story by
opening its issue; until then, it is a draft.

Out of scope for now: `serve`, the LangChain chat-model wrapper, the LangGraph agent and evals.

## US-01: Project skeleton and CI (draft)

- [ ] `uv` project for Python 3.13 with a `terllm` command (`typer`) that prints its version
- [ ] `ruff` and `pytest` configured; one test passes
- [ ] CI on Linux runs `ruff check`, `ruff format --check` and `pytest` on every pull request
- [ ] A test fails if any test tries to reach the network

## US-02: Reset-time and error parsing (draft)

- [ ] Reset time from `Retry-After` (seconds and HTTP date), `x-ratelimit-reset-*`, OpenRouter's epoch reset and
      Gemini's `retryDelay`; 60 s estimate when none is present
- [ ] Failures classified: rate limited, key or account problem, model gone, request at fault, transient
- [ ] Table tests for every case, with a fixed clock in UTC

## US-03: Keys and config (draft)

- [ ] Keys read from the OS keychain, then environment variables
- [ ] JSON config with a priority list, `prefer`, `exclude` and `pin`
- [ ] A test proves no key appears in output or errors

## US-04: `terllm ask` with failover (draft)

- [ ] Tries models in priority order and switches only on a real failure
- [ ] Prints which model stopped and until when on stderr
- [ ] Cooldowns and daily usage stored in an atomically written state file; the model is used again once its
      cooldown has expired

## US-05: `terllm status` and `terllm models` (draft)

- [ ] `status` shows each model, whether it is limited and until when, and today's usage
- [ ] `models` lists the models available with the user's keys
