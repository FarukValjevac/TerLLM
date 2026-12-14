# TerLLM

**Free-tier LLMs in your terminal, with automatic failover.**

TerLLM runs coding work on the free tiers of cloud LLMs. It always starts with the strongest model on your list. When
that model hits a limit, TerLLM tells you which model stopped and until when, moves to the next one, and switches back
once the limit has expired. Paid keys are only a fallback, and local models are out of scope.

## A proof of concept, built by a remote team

TerLLM is two things at once:

1. **A small, useful tool.** One command, `terllm ask`, that keeps working through a coding day on free tiers.
2. **A shared classroom for harness engineering.** Everyone who joins builds the tool *and* the harness around it:
   the files, roles and checks that let people and coding agents work on one codebase without stepping on each
   other.

It is a proof of concept. The goal is to learn together and to show what a clean harness looks like on a real
project, not to ship a polished product. Expect rough edges, decisions that change, and plenty of room to shape it.

The team is remote and asynchronous. Nobody needs to be online at the same time: work is split into small stories,
each sub-issue is one branch and one pull request, and the conversation happens in issues and reviews. If you want to
learn how teams work with coding agents, this is a good place to practise.

## Status

Planning. There is no code yet. The goal of v1 and its decisions are in [docs/PLAN.md](docs/PLAN.md); the stories are
[issues labelled User Story](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20label%3A%22User%20Story%22),
tracked on the [board](https://github.com/users/FarukValjevac/projects/15). This README will describe only what works.

## What it will do

The first version has three commands:

| Command | What it does |
| --- | --- |
| `terllm ask "<prompt>"` | Tries the models in your priority order and prints a notice on stderr when it switches. |
| `terllm status` | Shows each model, whether it is limited and until when, and today's usage. |
| `terllm models` | Lists the models your keys give you access to. |

Once v0.1.0 is released, it installs on macOS and Linux with either of:

```sh
brew install FarukValjevac/tap/terllm
uv tool install terllm
```

Later, `terllm serve` will offer an OpenAI-compatible endpoint on `127.0.0.1`, so other tools can use TerLLM as their
model.

How routing works:

- Models are used in your priority order. TerLLM switches only when a limit is actually hit, never on a guess.
- The reset time comes from the provider (`Retry-After`, the `x-ratelimit-*` headers, OpenRouter's reset time or
  Gemini's `retryDelay`). Without one, TerLLM waits 60 seconds and says it is an estimate.
- Failures are told apart. Only a rate limit, a missing model or a server error puts a model on cooldown. A bad key
  or a prompt that is too large is reported, and the model stays available.
- Keys live in your OS keychain or in environment variables, never in a config file or a log.

Providers at the start: Google Gemini (AI Studio) and OpenRouter's `:free` models.

> **Privacy:** some free tiers, including Gemini's, may use your prompts to train models. TerLLM sends source code,
> so check each provider's terms before you add its key.

## Stack

Python 3.13, [uv](https://docs.astral.sh/uv/), `typer`, `keyring`, `filelock`, `pytest` and `ruff`. Every provider
speaks the OpenAI API. The router is our own code, so it can read rate-limit headers and errors directly. LangChain
and LangGraph come in later, for a chat-model wrapper and a coding agent.

## What you learn here

The repository is meant to be a textbook example of harness engineering, in a handful of short files you can copy
into your own projects:

| File | What it teaches |
| --- | --- |
| `AGENTS.md` | Everything a coding agent needs on its first message: what the project is, the commands, the layout, the rules and the traps. Under 100 lines. |
| `docs/PLAN.md` | The goal of a version, the decisions behind it and the module map. Stories and their checkbox criteria are GitHub issues. |
| `.claude/agents/` | Two roles: an implementer builds a story, a reviewer checks it with fresh context and read-only access. |
| `.claude/commands/story.md` | `/story US-NN`: one branch, one pull request, one review, merge on green CI. |
| `docs/LEARNINGS.md` | A few lines whenever something goes wrong that a rule would have prevented. |
| `.github/workflows/ci.yml` | Lint and tests on every pull request, plus a check of the title and the linked issue. |

The rules we keep:

- Tests never call the network. Providers are mocked, and the clock is fixed.
- Keys never appear in output, errors or fixtures, and a test checks that.
- The clock and HTTP are injected, so every edge case can be tested.
- Nobody lowers a check to get CI green.
- Only the maintainer tags and releases.

This project follows [GoLLM](https://github.com/FarukValjevac/GoLLM), an earlier attempt in Go. Its main lesson:
keep the process light. GoLLM ended up with more Markdown than code. Here it is one pull request per sub-issue, one
review and short descriptions.

## Contributing

Everyone is welcome, especially if you are new to coding agents or to harness engineering. You don't need an API key:
everything is tested offline.

Read [CONTRIBUTING.md](CONTRIBUTING.md), then pick an issue labelled
[good first issue](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
or [contributions welcome](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22contributions%20welcome%22).
Have an idea for a story or for the harness itself? [Open an issue](https://github.com/FarukValjevac/TerLLM/issues/new/choose)
and pick a form. Security problems are reported privately, as [SECURITY.md](SECURITY.md) describes.

## Related

- [stackexpiry](https://github.com/FarukValjevac/stackexpiry) and
  [pq-readiness](https://github.com/FarukValjevac/pq-readiness): two tools built with the same way of working.
- [agent-skills](https://github.com/FarukValjevac/agent-skills): the agent skills these projects are built with.

## License

[MIT](LICENSE) © Faruk Valjevac
