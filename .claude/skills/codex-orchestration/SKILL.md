---
name: codex-orchestration
description: Division of labor for this repo. Opus (Claude) is the planner, orchestrator and reviewer; all implementation and token-heavy work (writing/editing code, large exploration, long debugging, test writing) is done by the local `codex` CLI. Use on every task in mujoco-sim that involves writing code or heavy research, alongside the smartwork skill.
---

# codex-orchestration: Opus thinks, Codex builds

Always apply this together with `smartwork`. Smartwork decides *what* gets built (the user owns
structural decisions). This skill decides *who* builds it.

## Roles

**Opus (Claude) does:**
- planning, and asking the user about anything ambiguous (smartwork rule 1);
- writing a self-contained brief for Codex in `.claude/plans/<phase>_<topic>.md`;
- launching and monitoring Codex runs;
- reviewing Codex's diff and report against the brief, and re-running the verification itself;
- small corrective edits found in review (a few lines), when bouncing them back to Codex costs more;
- keeping `CLAUDE.md` and memory current.

**Codex does** (everything token-heavy):
- writing and editing code, tests, and fixtures;
- broad code exploration and research inside the repo;
- tuning parameters, debugging physics, running long experiments;
- writing its own implementation report next to the brief.

Opus does not write the bulk of a feature itself and does not use its own subagents for work
Codex can do. If Codex can't do something (no network, needs credentials, interactive), Opus
does that one step and hands back.

## Brief template (`.claude/plans/<name>.md`)

1. Read-first pointers (CLAUDE.md sections, reference modules) and the hard rules: do not edit
   CLAUDE.md, do not `pip install` (Codex has no network; Opus installs and pins deps first).
2. Goal and explicit non-goals.
3. Decisions already made by the user (quote them; Codex must not re-decide).
4. Interfaces: module paths, function signatures, schemas, file formats.
5. Verification Codex must run and report, with exact commands, plus regressions that must still pass.
6. Report format: files changed, measured results, anything not done, and any disagreements
   (argue them; don't silently change scope or thresholds).

## Running Codex

```
codex exec -C <repo> -c model_reasoning_effort="medium" -s workspace-write "<prompt pointing at the brief>" < /dev/null > .claude/plans/<name>_codex.log 2>&1
```
- Run it as the Bash tool's background command itself (`run_in_background: true`); never with a
  trailing `&`, which gets it killed.
- Effort: `medium` for well-specified plumbing (endpoints, UI, tests, refactors); `high` for
  grasp/physics logic, physics debugging, or briefs with open design questions.
- Model: the config default unless the user says otherwise.
- Run independent briefs in parallel; serialize briefs that touch the same files.
- Ask Codex to write its report to `.claude/plans/<name>_codex_report.md`.

## Review checklist (Opus, at the end)

- `git diff --stat`, then read the diff for the files the brief names. Check it against the brief:
  scope, interfaces, decisions honored, and that no thresholds were loosened.
- Re-run the brief's verification commands yourself; never accept Codex's numbers unverified.
- **UI and visual checks belong to the user** (2026-12-09): do not click through the UI in a browser. Start the
  app, give the user a numbered click-checklist with the expected results, and wait for their verdict.
- Delete scratch dirs Codex leaves behind (e.g. `.pytest_*`) if they are not git-ignored.
- Record the outcome in CLAUDE.md (what landed, measured results, known gaps).
- Tell the user what was verified, what wasn't, and what is still open.
