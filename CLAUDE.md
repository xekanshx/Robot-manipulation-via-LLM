# CLAUDE.md — mujoco-sim

Persistent instructions for Claude. Project knowledge lives in `docs/`; this file holds only the
working rules, the commands, and where to look.

**Follow the `smartwork` skill (`.claude/skills/smartwork/SKILL.md`) on every task:** ask instead
of deciding on anything ambiguous, push back with reasons when you disagree, and keep the docs
current in the same task. **Also follow the `codex-orchestration` skill
(`.claude/skills/codex-orchestration/SKILL.md`):** Opus plans, orchestrates and reviews; the local
`codex` CLI does all implementation and token-heavy work.

Remote: `origin` = https://github.com/xekanshx/Robot-manipulation-via-LLM (local `master` pushes to `main`).

## Where things are recorded

| File | Holds | Update when |
|---|---|---|
| `docs/REQUIREMENTS.md` | Purpose, core "LLM as policy-maker" workflow, grasp-learning roadmap | the product direction changes |
| `docs/ARCHITECTURE.md` | Repo layout, app/scenes/robots/skills, per-phase design (upload, pick-place, agent) | code, layout, entry points or conventions change |
| `docs/DECISIONS.md` | Dated decisions log (who decided, the alternatives, why) | any structural decision is made |
| `docs/STATUS.md` | Phase progress table, current scope, known state, **open questions** | a phase moves, or a question is raised or resolved (move resolved ones into DECISIONS) |
| `docs/reports/` | Implementation reports | a report is worth keeping outside `.claude/plans/` |
| `.claude/plans/` | Codex briefs, logs, Codex reports per phase | each Codex run |

Read STATUS.md first to see where the project stands. Keep entries short and dated (YYYY-MM-DD).

## Commands

```
.venv\Scripts\python.exe -m llm_policy_maker.app                       # app at http://127.0.0.1:8100
.venv\Scripts\python.exe -m pytest tests                               # test suites
.venv\Scripts\python.exe -m llm_policy_maker.skills.verify --out verify_out   # tube-hold skill verifier
.venv\Scripts\python.exe -m llm_policy_maker.skills.shadow_pick_place <object_id> [--sweep]
.venv\Scripts\python.exe -m llm_policy_maker.agent.run <object_id> --task lift|place_at [--fake-script f.py]
.venv\Scripts\python.exe -m llm_policy_maker.agent.drive start|step|status|finish --session sessions/<name>
.venv\Scripts\python.exe -m llm_policy_maker.inference scene <cid>                 # planner: table + instructions for a plan
.venv\Scripts\python.exe -m llm_policy_maker.inference plan <cid> --file plan.json  # planner: run saved skills, finishes the command
```

Packages sit at the repo root (no `src/`), so run everything from the root.

## Standing rules

- **The user owns structural decisions.** Never assume a missing detail; ask.
- **Paid LLM calls (Amazon Bedrock, AWS profile `mujoco-sim`; or a key the user enters under Connect via API)
  only when the user asks.** A command the user sends with the API agent switch counts as asking; Claude never
  enters keys or sends API-agent commands itself (tests use fake clients). Routine agent tests use
  driver mode (`agent.drive`). Keys live only in `~/.aws/credentials`, never in the repo.
- **UI and visual checks are the user's.** Claude reviews code, re-runs tests, and hands over a click-checklist;
  it does not drive the browser itself.
- **Codex runs:** default `-c model_reasoning_effort="medium"`, `high` for grasp/physics logic or open design
  questions. Codex's sandbox has no network (Claude installs and pins deps). Launch
  `codex exec ... < /dev/null` as the background command itself, never with a trailing `&`. Codex leaves
  permission-locked `.pytest_*` scratch dirs in the root (git-ignored; delete by hand).
- Never accept Codex's numbers unverified: re-run the brief's verification yourself.
