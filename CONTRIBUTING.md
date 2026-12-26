# Contributing

Contributions are welcome. TerLLM is a proof of concept that a remote team builds together to learn harness
engineering: how people and coding agents share one codebase through small stories, clear rules and automatic
checks. The tool matters, but how we build it matters as much.

Setup should never be the hard part. There is no database, no server and no `.env` file, and you need no API key:
every test runs offline.

## How we work as a remote team

- **Asynchronous by default.** Nobody needs to be online at the same time. Decisions and questions go into issues and
  pull requests, so whoever comes next can read them.
- **One sub-issue, one branch, one pull request.** Each story is an issue labelled `User Story` with checkbox
  acceptance criteria, split into sub-issues small enough for one pull request. [docs/PLAN.md](docs/PLAN.md) holds
  the goal of the version and the decisions behind it. The maintainer approves a story before work starts.
- **One review.** A pull request gets one review and, once CI is green, it merges. No long review loops.
- **Short writing.** A pull request description says what changed, why, and how it was tested. A few lines are
  enough. We want more code than Markdown.
- **Learning in the open.** When something goes wrong that a rule would have prevented, add a few lines to
  `docs/LEARNINGS.md`. Mistakes are useful here.

## Picking an issue

Issues labelled [`contributions welcome`](https://github.com/FarukValjevac/TerLLM/labels/contributions%20welcome) are
open to everyone, whether this is your first contribution or your tenth. The small, easy ones also carry
[`good first issue`](https://github.com/FarukValjevac/TerLLM/labels/good%20first%20issue).

To take an issue, comment that you take it and start working; you do not need to wait for permission. An issue someone
has taken in a comment is theirs, so pick one nobody has claimed. If you stop working on it, say so in a comment and it
becomes free again. Take an issue only when you can finish it soon: open a pull request within 24 hours of your
comment. Without one, the issue becomes free again.

The first story, US-01 (the project skeleton, CI and the harness), is built by the maintainer. Contributor issues
open once it is merged.

Issues labelled [`maintainer only`](https://github.com/FarukValjevac/TerLLM/labels/maintainer%20only) need the
maintainer's accounts, secrets or admin rights, such as PyPI, the Homebrew tap or repository settings. They are not
open to contributors.

Want to propose a story or a change to the harness itself? Open an issue with the matching form. Harness ideas are as
welcome as code: a clearer rule in `AGENTS.md`, a better check in CI, a sharper reviewer prompt.

## Development loop

You need one thing: [uv](https://docs.astral.sh/uv/). It installs Python and every dependency, pinned in `uv.lock`, on
first use.

```sh
git clone https://github.com/<you>/TerLLM   # your fork
cd TerLLM
uv sync
uv run ruff check            # lint, same as CI
uv run ruff format --check   # formatting; `uv run ruff format` fixes it
uv run pytest                # all tests, offline
```

CI runs the same commands on every pull request, and checks that its title has a prefix and its body closes an issue.
If a check fails, its log says what to fix.

## Tests

Every pull request includes a test and keeps `uv run pytest` green.

- **No model and no network.** Agents run on fake chat models (`GenericFakeChatModel`). HTTP clients are injected, and tests answer them with `httpx2.MockTransport` (the `serve` fixture). A test that reaches the network is a bug.
- **A fixed clock and UTC.** Reset times and cooldowns are tested with an injected clock, never with `sleep`.
- **Table tests** (`pytest.mark.parametrize`) for every parser of reset times and errors.
- **No secrets.** Keys never appear in output, errors or fixtures, and tests check that they don't. Test data uses
  made-up values.

## Evals

`evals/tasks/` holds small coding tasks, each a `prompt.md`, a `project/` folder, a hidden `test_check.py` and a
reference fix in `solution/` (a test checks that it passes). `uv run python evals/run.py [provider/model ...]` scores
each model on every task, pinned so there is no failover. The agent works in a temporary copy: its edits are approved,
its shell commands refused, so nothing a model writes runs unattended but the check, which runs without the key
variables. Tasks passed, tasks the model could not take (`unavailable`: rate-limited or cooling down), model calls and
seconds go to `evals/results.json` after each model. It uses your real keys and spends free-tier requests, so it never
runs in CI or in `uv run pytest`: the maintainer runs it by hand when the default model order changes, before a
release, or when a change to the prompts or tools could change how well models do.
It ends by printing `DEFAULT_PRIORITY` reordered by the results (most tasks passed, then fewer model calls); paste it
into `config.py` in the same pull request as the new results, or the test that checks the defaults against them fails.

## Working with a coding agent

Most work here is done with a coding agent, and that is the point: you learn how to steer one well. The bar is the same
as for any pull request: you are responsible for what you submit.

- Point your agent to [AGENTS.md](AGENTS.md): the commands, the layout and the rules it must follow.
- With Claude Code, run `/story US-NN` (or `/story <issue number>`). It takes the next free sub-issue of the story,
  builds it with the `implementer` agent on its own branch, opens the pull request, and has the `reviewer` agent
  check it with fresh context and read-only tools. Fix what it finds, then post the findings and
  the fixes as a pull request review of type "comment" that starts with "Automated review", before you ask for the
  maintainer's review.
- With another agent, give it the [agent skills](https://github.com/FarukValjevac/agent-skills) this project is built
  with, such as [github-story-to-merge](https://github.com/FarukValjevac/agent-skills/tree/main/skills/github-story-to-merge).
- **Understand your diff.** If a reviewer asks why a line is there, you should be able to answer.
- **Keep it scoped.** Remove unrelated reformatting and renames before you open the pull request.
- **Don't lower a check to get green.** If a rule is wrong, propose a change to it in an issue.

Pull requests that are clearly unreviewed output (large unexplained diffs, tests that do not run) will get change
requests or be closed.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Make one change. Small pull requests get reviewed and merged faster.
3. Use prefixed commit messages and a prefixed pull request title: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
   `ci:`, `chore:`.
4. Link the issue with `Closes #<number>`.
5. Fill in the pull request form: what and why, how it was tested.

Pull requests are squash merged. A contributor's pull request merges by itself (`merge.yml`) once the maintainer
approved it and CI is green, unless it changes a workflow: the maintainer merges that one. A push after the approval
needs a new one.
The maintainer's agents merge their own work after one review and green CI, without waiting for the maintainer.
Contributors do not release: see [Releases](#releases).

Never expose a secret: no keys, tokens, `.env` contents, local paths or private data in code, tests, docs, commits,
issues or pasted logs. If you find one, report it privately as [SECURITY.md](SECURITY.md) describes.

## Dependencies

Add a dependency with `uv add <package>` (or `uv add --dev` for tools), which updates `pyproject.toml` and `uv.lock`
together; commit both. Dependabot opens one grouped pull request a month for Python packages and one for GitHub
Actions, and CI checks them like any other pull request. `dependency-review` fails a pull request that adds or updates
a dependency with a known vulnerability. The Homebrew formula takes its dependencies from the release on PyPI, so it is
as current as the latest published release.

## Releases

A release goes out when its pull request is merged. Nothing after the merge waits for anyone.

[release-please](https://github.com/googleapis/release-please) keeps one pull request titled
`chore: release x.y.z` up to date with every merged `feat:` (next minor version) and `fix:` (next patch
version): the version in `pyproject.toml`, `uv.lock` and `.release-please-manifest.json`, and `CHANGELOG.md`. A test
checks that the three versions agree. That is why pull request titles need a prefix: they become the changelog.

Before the merge, the maintainer can run `uv run pytest -m live`, worth it when a change touches the providers: smoke
tests against the real ones (an `ask` per provider, a session edit, a failover). They need both a Gemini and an
OpenRouter key, in the keychain or the environment, and spend a few free-tier requests. Plain `uv run pytest` and CI
skip them.

The maintainer's agents squash-merge the release pull request once it has been reviewed (the version and the changelog
match what was merged since the last release) and every check on its newest commit is green, never on a red or running
one. It also merges by itself once the maintainer approved it and every check is green. The merge
creates the tag `vX.Y.Z` and the GitHub release, and starts `release.yml`, which publishes to PyPI and Homebrew. Nobody
pushes a tag by hand.

`release.yml` stops when the tag is not `v` plus the `version` in `pyproject.toml`, runs the tests and builds with
`uv build`. The `publish` job then uploads to PyPI from the `pypi` environment with trusted publishing: no token is
stored anywhere. Next, `uvx terllm@<version> --version` must work on Linux and macOS; it retries for five minutes while PyPI's index catches up. Then `homebrew-formula` writes
`Formula/terllm.rb` from the release on PyPI with freshly resolved resources. `homebrew-bottle` builds a bottle of it
on macOS arm64 (macOS 15) and Linux (Homebrew has no Intel bottles for its dependencies), `bottle-upload`
attaches the bottles to the GitHub release, and `homebrew-bottle-merge` adds their `bottle do` block to the formula. `homebrew-pour` then installs that formula from
the bottles on both systems, failing if brew builds from source, and runs `brew test` and `terllm --version`.
Last, `homebrew-publish` pushes the formula to [homebrew-tap](https://github.com/FarukValjevac/homebrew-tap); only this
job, which runs no package code, sees `PACKAGES_TOKEN`. If a run fails before publishing, fix it and run `release.yml`
by hand on the tag (Actions, "Run workflow", use workflow from: the tag). If every failed job failed only because GitHub
had no free runner, `release-retry.yml` runs them again by itself, up to 5 times. After that, or if a Homebrew job fails
for another reason, re-run the failed jobs by hand. Re-running a release that already reached the tap builds new bottles
with the next rebuild number (`...bottle.1.tar.gz`) and pushes them to the tap; the old bottles stay on the release.
`bottle-upload` never overwrites a bottle on the release: if one with the same name is there, it fails, and the bottle
may be deleted by hand only if the tap does not use it.

Once, before the first release: on pypi.org, add a pending trusted publisher for the project `terllm` with owner
`FarukValjevac`, repository `TerLLM`, workflow `release.yml` and environment `pypi`. Add `PACKAGES_TOKEN`, a
fine-grained token with Contents read/write on homebrew-tap only, as a secret of the `pypi` environment. The environment
has no required reviewers, because the release pull request was already reviewed, and allows only `v*` tags.

## Reporting issues

[Open an issue](https://github.com/FarukValjevac/TerLLM/issues/new/choose) and pick a form:

- **Bug report**: the version, the command, what happened and what you expected. Leave out keys.
- **Story proposal**: what a user should be able to do, and the acceptance criteria.
- **Harness improvement**: a rule, check, role or file that would make working here easier.
- **Question**: anything about the project, the stack or the way we work.
