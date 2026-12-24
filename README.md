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
| Wraps | a model, to turn it into a coding agent | coding agents, so what they build can be trusted |
| Made of | tools, middleware (failover, retries, call limits, approval), instructions, state | `AGENTS.md`, agent roles, `/story`, CI, branch protection, `LEARNINGS.md` |
| Built with | LangChain and LangGraph | Claude Code and GitHub |
| Here it is | the product | how the product is built |

The centrepiece of the agent harness is `FreeTierFailover`, a LangChain middleware that wraps every model call. It
reads each provider's rate-limit signals, puts a limited model on cooldown until its reset time and brings it back
afterwards. LangChain's own fallback middleware switches models but has no cooldowns, reset times or switch-back.

It is a proof of concept: the aim is to learn harness engineering and to end up with a tool worth using, not a
polished product.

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

TerLLM was built this way without the AI Factory up to 0.5.0; since then it has also been worked on with it.

The files that make this work are short enough to copy into your own projects:

| File | What it does |
| --- | --- |
| `AGENTS.md` | Everything a coding agent needs on its first message: what the project is, the commands, the modules, the rules and the traps. Under 100 lines. |
| `docs/PLAN.md` | The goal of each version, the decisions behind it and the module map. |
| `.claude/agents/` | The two roles: an implementer builds a sub-issue, a reviewer checks it. |
| `.claude/commands/story.md` | `/story US-NN`: one branch, one pull request, one review, merge on green CI. |
| `docs/LEARNINGS.md` | What went wrong and which rule now prevents it. |
| `.github/workflows/` | Lint and tests on every pull request, a check of the title and the linked issue, and releases. |


## Status

Early: keys, config, failover, `terllm ask`, `terllm status`, `terllm models` and the session (`terllm`) with its
slash commands work. The agent reads and searches your code, and in the session it edits files and runs commands
after you approve each one. This README describes only what works. The goal of v1 and its decisions are in [docs/PLAN.md](docs/PLAN.md) and the stories
are [issues labelled User Story](https://github.com/FarukValjevac/TerLLM/issues?q=is%3Aissue%20label%3A%22User%20Story%22).

```sh
terllm key set openrouter                     # or export OPENROUTER_API_KEY / GEMINI_API_KEY
cd my-project
terllm ask "What does this project do?" > answer.txt
terllm ask < question.txt                     # without an argument, or with -, the question comes from stdin
```

The agent reads files and searches them by name and by text, only inside the folder it was started in. With `ask`
it never changes files or runs commands. Each tool call shows one line on stderr, such as `read_file src/app.py`,
with no file contents. For a part that needs a lot of reading, such as surveying a module, the agent can hand it to a
subagent with `task`: it reads and searches in a fresh context, with the same models, failover and call limits, and
only its answer comes back (shown as `task <description>`). A subagent cannot start one of its own, and with `ask` it
never changes anything either. The answer goes to stdout, and the tool lines and notices about models switching go to stderr, so
`answer.txt` holds only the answer. `ask` exits with 0 when it answered, 1 when no key is set or the config is invalid,
2 when the question is empty, 3 when no model is available right now (the message says until when) and 4 when it
stopped at a call limit.

Call limits stop an agent that loops: one question gets at most 15 model calls in `ask` and 30 in the session (a
failover to the next model within one call does not count), and 30 tool calls. The last allowed model call gets no
tools: the agent answers from what it has read and says what it could not check. At the tool call limit the agent
stops without an answer and says so: `ask` on stderr with exit code 4, the session as a dimmed notice, after which it
goes on as if the question had not been asked. Ask something narrower to stay under it.
Each subagent has 15 model calls and 30 tool calls of its own, and one question starts at most 3, so it costs at most
60 model calls in `ask` and 75 in the session.

`terllm` on its own starts a session: type a question, get the answer, and ask a follow-up; the session remembers
the conversation, also after you leave: `terllm` started again in the same folder goes on where you left off, each
folder with its own conversation, and `/clear` starts a new one. The conversations are kept in `sessions.sqlite` in
TerLLM's data folder (`~/Library/Application Support/terllm` on macOS, `~/.local/share/terllm` on Linux), readable by
you only. The toolbar at the bottom shows the model in use: `auto` and the model that
answered last, or the pinned model. Each answer ends with a dimmed line naming its model, such as
`— gemini/gemini-4-hydrogen`. Tool lines and notices about models switching show dimmed on lines of their own. Ctrl-C
cancels the answer being written and returns to the prompt, as if the question had not been asked; Ctrl-D or `/exit`
leaves.
Without a terminal (stdin piped or redirected), `terllm` prints its help.

In the session the agent can also edit files and run shell commands in the folder, each only after you say yes.
Before a command it shows the whole command and the folder it runs in. Before an edit it shows the file and a diff
of at most 20 lines, each cut at 200 characters; every cut is marked (`…`, `... 5 more lines`), the question says how
much is hidden, and `a` shows the whole diff. Keys are redacted and control characters show escaped (`\x1b`, `\r`),
so nothing shown can rewrite your terminal. `Apply? [y/N]` or `Run? [y/N]` takes `y` or `yes`; anything else, Enter,
Ctrl-C or Ctrl-D refuses that change, the agent is told so and goes on without it. A command runs with your rights,
not in a sandbox, so read it before you say yes. Ctrl-C while the agent works cancels the turn as usual, but changes
you already approved in that turn stay in your files: the conversation forgets them, your folder does not. A subagent
can change files and run commands too, asked for in the same way under its task (`task <description>: Edit app.py:`);
its task line shows again as it goes on after your answer. For work
of several steps the agent keeps a to-do list, shown dimmed whenever it changes and before the change it leads to:
`[ ]` to do, `[~]` in progress, `[x]` done.

A line starting with `/` is a command for the session, never a question; Tab completes the commands and model IDs:

| Command | What it does |
| --- | --- |
| `/model` | Lists your models in priority order with their status; pick one by number or ID to pin it for this session. |
| `/model <id>` | Pins a model directly: any `provider/model` ID, also one not in your config. |
| `/model auto` | Goes back to your priority order with failover. |
| `/models`, `/status` | Show what `terllm models` and `terllm status` show. |
| `/clear` | Starts a new conversation. |
| `/help`, `/exit` | List the commands; leave. |

A pinned model that hits a limit is not switched: the session says which limit and until when, and suggests
`/model auto`.

`terllm status` shows each model in your priority order: available or limited, until when in your local time (marked
"(estimated)" when the provider gave no reset time), why it is limited, and the requests sent today (Gemini's day
starts at midnight Pacific, OpenRouter's at midnight UTC). It reads only your config and the state file: no network,
no key, no writes. `terllm status --json` prints the same data as a JSON list, with times in ISO 8601 UTC.

`terllm models` lists, for each provider with a key, the models it gives you, with their context size and tool support
from the models.dev catalogue (`?` when it does not know). OpenRouter is filtered to its `:free` models. Gemini is
not: its list holds every model your key can see, including ones its free tier does not cover and ones that cannot
chat, such as embeddings (their tool support shows `no` or `?`). A provider without a key is
listed as `no key`; one that fails is reported on stderr and the others still list. Offline, the catalogue comes from
its cache and stderr says from when. `terllm models --json` prints the same data as JSON. It exits with 0 when at
least one provider listed its models, 1 otherwise.

### `terllm serve`

`terllm serve` puts your model order behind an OpenAI-compatible API on `127.0.0.1:8765` (`--port` picks another port,
`0` a free one), so other tools get the same failover. It listens on 127.0.0.1 only and there is no option to listen
elsewhere. So that a web page in your browser cannot use it either, it answers only requests addressed to
`127.0.0.1:<port>` or `localhost:<port>` (others get a 403) and only JSON bodies (others get a 415). `POST
/v1/chat/completions` takes `system`, `user` and `assistant` messages with text content and answers with the model that
answered in `model`; the request's own `model` is ignored. TerLLM adds no tools and no instructions of its own. `GET
/v1/models` lists your order. Streaming and client tools are not supported yet: a request with `stream: true` or `tools`
gets a 400, as does a malformed one; when no model is available it gets a 503 with the reason. Notices about models
switching go to stderr; Ctrl-C stops it.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")  # any key: TerLLM uses your own
reply = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hi"}])
print(reply.model, reply.choices[0].message.content)
```

## What it will do

| Command | What it does | Version |
| --- | --- | --- |
| `terllm ask "<question>"` | The agent reads and searches the current folder and answers, failing over between models as limits are hit. Works now. | v1 |
| `terllm status` | Each model, whether it is limited and until when, and today's usage. Works now. | v1 |
| `terllm models` | The models your keys give you access to: OpenRouter's `:free` ones and every model your Gemini key sees. Works now. | v1 |
| `terllm` | An interactive session that remembers the conversation; `/model` picks or pins a model, `/status`, `/models`, `/clear`, `/help` and `/exit` do what they say. Works now. | v1 |
| (in the session) | The agent edits files or runs commands only after you approve each one, and plans as a to-do list. Works now. | v2 |
| `terllm key set <provider>` / `terllm key remove <provider>` | Store or remove a Gemini or OpenRouter key in the OS keychain; `GEMINI_API_KEY` and `OPENROUTER_API_KEY` work too. Works now. | v1 |

It installs from [PyPI](https://pypi.org/project/terllm/) on macOS and Linux with uv:

```sh
uv tool install terllm
```

Or with Homebrew, which installs a prebuilt bottle (macOS 15 or later on Apple silicon, Linux x86_64; on an Intel Mac use `uv tool install terllm`):

```sh
brew install FarukValjevac/tap/terllm
```

Native Windows is not supported yet. WSL is the better way to try TerLLM there, but it is not tested.

How failover works:

- Models are used in your priority order. TerLLM switches only when a limit is actually hit, never on a guess.
- The reset time comes from the provider (`Retry-After`, the `x-ratelimit-*` headers, OpenRouter's reset time or
  Gemini's `retryDelay`). Without one, TerLLM waits 60 seconds and says it is an estimate.
- Failures are told apart. Only a rate limit, a missing model or a server error puts a model on cooldown. A bad key
  is reported and its provider is skipped until TerLLM starts again; a prompt that is too large skips the model for
  that request only. A model that the models.dev catalogue says is too small, or has no tool use, is skipped before
  anything is sent.
- Keys live in your OS keychain or in environment variables, never in a config file or a log.
- `config.json` in your config folder can set `priority`, `prefer`, `exclude`, `pin` and `paid`. Models in `paid`
  cost money and are tried only after every free model; a pinned model still runs alone. An OpenRouter model without
  `:free` is paid with the same key and needs credits on your account. When a paid model answers, TerLLM says so.

> **Privacy:** some free tiers, including Gemini's, may use your prompts to train models. `ask` and the session send
> the provider the contents of every file the agent reads in your folder (and in the session the output of every
> command it runs, redacted of your keys), so check each provider's terms before you add its key. Files whose names
> look secret (`.env`, `*.pem`, `*.key`, SSH keys, `.netrc`, `.npmrc`, `.pypirc`, `credentials*`, `.git/config` and the
> like) are never read or listed; a secret in any other file is sent like the rest of the code.

## Stack

Python 3.13 with [uv](https://docs.astral.sh/uv/). LangChain's `create_agent` and middleware, with `ChatOpenAI` for both
providers (they speak the OpenAI API); LangGraph for the session's memory (in SQLite) and approvals. `typer`,
`prompt_toolkit`, `keyring` and `filelock` for the command line, keys and state. `httpx2` for HTTP. `pytest` with fake
chat models and `httpx2.MockTransport`, so no test calls a model or the network. `ruff` for lint and format.

## Contributing

Issues and pull requests are welcome; [CONTRIBUTING.md](CONTRIBUTING.md) explains how. No API key is needed: everything
is tested offline. Security problems are reported privately, as [SECURITY.md](SECURITY.md) describes.

## Related

- [stackexpiry](https://github.com/FarukValjevac/stackexpiry) and
  [pq-readiness](https://github.com/FarukValjevac/pq-readiness): two tools built the same way.
- [agent-skills](https://github.com/FarukValjevac/agent-skills): the agent skills these projects are built with.

## License

[MIT](LICENSE) © Faruk Valjevac
