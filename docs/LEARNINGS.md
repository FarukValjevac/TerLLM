# Learnings

When something goes wrong that a rule would have prevented, add an entry: what happened, and the rule that now
prevents it (in `AGENTS.md`, an agent role, CI or the plan). Newest first. A few lines each.

```
## YYYY-MM-DD: <what went wrong, in a few words>

What happened, in one or two sentences. The rule now: <where it lives and what it says>.
```

## 2026-12-16: LangChain's fallback middleware calls a limited model again on every call

`ModelFallbackMiddleware` keeps no memory between calls: after a 429 it still tries the primary model first next
time, and it falls back on any exception, bugs included. We took its shape (`wrap_model_call`, one
`request.override(model=...)` per attempt, LangGraph's control-flow exceptions left alone) and not the rest. The rule now: `FreeTierFailover` falls
back only on classified provider failures, keeps cooldowns in the state and starts each call at the top of the list.

## 2026-12-14: Green checks passed code a reviewer would reject (from an earlier project)

An agent built a feature whose tests and lint were green, but the code had backend URLs hard-coded in twenty places,
two ways of calling one API and modules reaching into each other. Nobody had read the diff as a reviewer would. The
rule now: `AGENTS.md` says "Green checks are not a review", only `models.py` holds base URLs, and the `reviewer`
agent checks every diff against the code standards, not only the acceptance criteria.

## 2026-12-14: More Markdown than code (GoLLM)

GoLLM, the Go version of this project, ran a pull request and a review loop for every small piece of work, plus
retrospectives and an observer session, and ended up with more documents than code. The rule now: one pull request
per sub-issue, one review, short pull request descriptions, and the plan lives in issues, not in long files.
