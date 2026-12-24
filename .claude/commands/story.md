---
description: Build the next open sub-issue of a TerLLM story — one branch, one pull request, one review
argument-hint: US-NN or a sub-issue number
---

Build one sub-issue of TerLLM from start to pull request: $ARGUMENTS

`$ARGUMENTS` is a story (`US-04`) or a sub-issue number (`16`). For a story, find its sub-issues with
`gh api repos/FarukValjevac/TerLLM/issues/<story>/sub_issues`. Pass `-R FarukValjevac/TerLLM` to every
`gh issue` and `gh pr` command, so a fork never becomes the target and take the first open one in order that nobody has
claimed in a comment and that is not labelled `maintainer only` (unless you are the maintainer). If none is free,
say so and stop.

The order matters here, so follow it:

1. **Claim.** Comment "I'm taking this" on the sub-issue (contributors only; the maintainer just starts).
2. **Branch** from an up-to-date `main`: `<number>-<short-slug>`, for example `16-failover-middleware`. Contributors
   work in their fork and open the pull request against `FarukValjevac/TerLLM`.
3. **Build** with the `implementer` agent. Give it the sub-issue number, its acceptance criteria and the branch.
4. **Check** yourself: `uv run ruff check`, `uv run ruff format --check`, `uv run pytest`. Do not go on while red.
   Decide on exit codes, never on piped output: `uv run pytest | tail -1` exits 0 when the tests fail.
5. **Pull request.** Push and open it against `FarukValjevac/TerLLM` (from a fork: `--head <you>:<branch>`) with a prefixed title (`feat: ...`) and a short body: `Closes #<number>`, what
   changed, how it was verified, which docs changed.
6. **Review** with the `reviewer` agent, in a fresh context. Give it the sub-issue's criteria, `gh pr diff <pr>` and
   the check output. Post its answer as a pull request comment that starts with "Review (fresh context,
   read-only)". Fix every real problem it finds on the same branch. One review: do not loop.
7. **CI.** Wait with `gh pr checks <pr> --watch` and merge only if that command itself exits 0 (never pipe it). If a
   check fails, read the log (`gh run view --log-failed`), fix, push and wait again. Never merge on red: `--admin`
   in step 8 skips the required checks, so nothing else stops a red merge.
8. **Merge.** Contributors stop here: once the maintainer approves, the pull request merges by itself (`merge.yml`,
   except when it changes a workflow), and you delete the branch in your fork.
   For the maintainer's own pull requests, `main` requires a code-owner approval the author cannot give, so the
   maintainer squash-merges on green CI with `gh pr merge <pr> -R FarukValjevac/TerLLM --squash --admin`, never on red,
   deletes the branch locally and on GitHub, ticks the sub-issue's criteria and the ones of
   the story it completes, and moves it to Done on the
   [board](https://github.com/users/FarukValjevac/projects/15).

If something went wrong that a rule would have prevented, add a few lines to `docs/LEARNINGS.md` in the same pull
request or a follow-up `docs:` one.
