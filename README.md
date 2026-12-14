# TerLLM

[![CI](https://github.com/FarukValjevac/TerLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/FarukValjevac/TerLLM/actions/workflows/ci.yml)

**A coding agent in your terminal that runs on free LLM tiers, and switches models when one runs out.**

TerLLM is a coding agent built with [LangChain](https://docs.langchain.com/). You ask about your project; it reads and
searches your code and answers. It runs on the free tiers of Google Gemini and OpenRouter and always starts with the
strongest model on your list. When that model hits a limit, TerLLM tells you which model stopped and until when, moves
to the next one, and switches back once the limit has expired.

## Harness engineering, twice

A model on its own is not reliable enough to work with. A harness is the structure around it: a clear goal, limited
tools, checks, retries, a person approving the risky steps, and a record of what happened. TerLLM is a proof of concept
that practises harness engineering on two levels:

| | The agent harness | The development harness |
| --- | --- | --- |
| Wraps | a model, to turn it into a coding agent | coding agents and people, so they can build one codebase together |
| Made of | tools, middleware (failover, retries, call limits, approval), instructions, state | `AGENTS.md`, agent roles, `/story`, CI, branch protection, `LEARNINGS.md` |
| Built with | LangChain and LangGraph | Claude Code and GitHub |
| Here it is | the product | how the product is built |

The centrepiece of the agent harness is `FreeTierFailover`, a LangChain middleware that wraps every model call. It
reads each provider's rate-limit signals, puts a limited model on cooldown until its reset time and brings it back
afterwards. LangChain's own fallback middleware switches models but has no cooldowns, reset times or switch-back.

The project is built by a remote, asynchronous team. Nobody needs to be online at the same time: work is split into
small stories, every sub-issue is one branch and one pull request, and the conversation happens in issues and reviews.
It is a proof of concept: the aim is to learn together and to end up with a tool worth using, not a polished product.

## How this repository is built

Every change follows the same path, and every step is public:

1. **A story.** An issue labelled `User Story`, written as "As a user, I want ... so that ...", with checkbox
   acceptance criteria. The maintainer approves it.
2. **Sub-issues.** The story is split into sub-issues small enough for one pull request each, on the
   [board](https://github.com/users/FarukValjevac/projects/15).
3. **`/story US-NN`.** A coding agent takes the next sub-issue: one branch, prefixed commits, tests first.
4. **A review with fresh eyes.** A second agent, read-only and without the first one's context, checks the diff
   against the acceptance criteria and the code standards. Green checks are not a review.
5. **A pull request** that closes the sub-issue, with green CI, squash-merged. The criteria are ticked on the issue.
6. **A lesson, when one is due.** When something goes wrong that a rule would have prevented, the rule goes into
   `AGENTS.md` and a few lines into `docs/LEARNINGS.md`.

The files that make this work are short enough to copy into your own projects:

| File | What it does |
| --- | --- |
| `AGENTS.md` | Everything a coding agent needs on its first message: what the project is, the commands, the modules, the rules and the traps. Under 100 lines. |
| `docs/PLAN.md` | The goal of each version, the decisions behind it and the module map. |
| `.claude/agents/` | The two roles: an implementer builds a sub-issue, a reviewer checks it. |
| `.claude/commands/story.md` | `/story US-NN`: one branch, one pull request, one review, merge on green CI. |
| `docs/LEARNINGS.md` | What went wrong and which rule now prevents it. |
| `.github/workflows/` | Lint and tests on every pull request, a check of the title and the linked issue, and releases. |

This project follows [GoLLM](https://github.com/FarukValjevac/GoLLM), an earlier attempt in Go. Its main lesson was to
keep the process light: GoLLM ended up with more Markdown than code.

## Status

Planning. There is no code yet. The goal of v1 and its decisions are in [docs/PLAN.md](docs/PLAN.md); the stories are
[issues labelled User Story](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20label%3A%22User%20Story%22).
This README will describe only what works.

## What it will do

| Command | What it does | Version |
| --- | --- | --- |
| `terllm ask "<question>"` | The agent reads and searches the current folder and answers, failing over between models as limits are hit. | v1 |
| `terllm status` | Each model, whether it is limited and until when, and today's usage. | v1 |
| `terllm models` | The free models your keys give you access to. | v1 |
| `terllm agent` | An interactive session where the agent plans as a to-do list and edits files or runs commands only after you approve. | v2 |

Once v0.1.0 is released, it installs on macOS and Linux with either of:

```sh
brew install FarukValjevac/tap/terllm
uv tool install terllm
```

How failover works:

- Models are used in your priority order. TerLLM switches only when a limit is actually hit, never on a guess.
- The reset time comes from the provider (`Retry-After`, the `x-ratelimit-*` headers, OpenRouter's reset time or
  Gemini's `retryDelay`). Without one, TerLLM waits 60 seconds and says it is an estimate.
- Failures are told apart. Only a rate limit, a missing model or a server error puts a model on cooldown. A bad key
  or a prompt that is too large is reported, and the model stays available.
- Keys live in your OS keychain or in environment variables, never in a config file or a log.

> **Privacy:** some free tiers, including Gemini's, may use your prompts to train models. TerLLM sends source code,
> so check each provider's terms before you add its key.

## Stack

Python 3.13 with [uv](https://docs.astral.sh/uv/). LangChain's `create_agent` and middleware, with `ChatOpenAI` for
both providers (they speak the OpenAI API); LangGraph for approvals in v2. `typer`, `keyring` and `filelock` for the
command line, keys and state. `pytest` with fake chat models and `respx`, so no test calls a model or the network.
`ruff` for lint and format.

## Contributing

Everyone is welcome, especially if you want to learn harness engineering, LangChain or working with coding agents.
You don't need an API key: everything is tested offline.

Read [CONTRIBUTING.md](CONTRIBUTING.md), then pick an issue labelled
[good first issue](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
or [contributions welcome](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22contributions%20welcome%22).
The maintainers are [@FarukValjevac](https://github.com/FarukValjevac) (lead) and
[@Subhadip-Paul2006](https://github.com/Subhadip-Paul2006).

Have an idea for a story, or for the harness itself? [Open an issue](https://github.com/FarukValjevac/TerLLM/issues/new/choose)
and pick a form. Security problems are reported privately, as [SECURITY.md](SECURITY.md) describes.

## Related

- [stackexpiry](https://github.com/FarukValjevac/stackexpiry) and
  [pq-readiness](https://github.com/FarukValjevac/pq-readiness): two tools built the same way.
- [agent-skills](https://github.com/FarukValjevac/agent-skills): the agent skills these projects are built with.

## License

[MIT](LICENSE) © Faruk Valjevac
