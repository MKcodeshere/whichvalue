# TEAM.md — whichvalue

Master rulebook: `/workspace/mk-coding-system/RULEBOOK.md`. Follow it strictly.

## Seats (project override)
| Role | Model | Provider | Model slug |
|---|---|---|---|
| Orchestrator + spec | Opus 5.6 | `claudeAgent` | `claude-opus-5-6` |
| Workers (parallel worktrees) | Sonnet 5.6 | `claudeAgent` | `claude-sonnet-5-6` |
| Reviewer | Gemini Neon | `antigravity` | `gemini-4-neon` |
| Astra | OFF | — | — |

## Poteto mode (required)
- Every Claude brief starts with `/pstack:poteto-mode`.
- Every Neon brief starts with `Read ~/.gemini/config/plugins/pstack/skills/poteto-mode/SKILL.md and worker.md before anything else.`

## Paths
- Repo: `/workspace/whichvalue`
- Package: `src/whichvalue/`
- Tests: `tests/`
- Specs: `docs/specs/`
- BIRD dev dataset: `/workspace/papers/bird-research/dev_20240627/` (`dev.json`, `dev_tables.json`, `dev_databases/`)
- Prior council docs: `/workspace/semantic-compiler/docs/council/`

## Gates (must pass before merge/push)
1. `uv run ruff check .`
2. `uv run pytest`
3. Benchmark runner works cleanly (`uv run python -m whichvalue.bench --help` and smoke/full runs as applicable).

## Constraints
- Never print, log, or commit secrets (`GROQ_API_KEY` is in env).
- Box has 15 GB RAM and no swap — keep on-disk indexes compact (< 3 GB) and cap parallel workers safely.
- One verifiable change per commit.
