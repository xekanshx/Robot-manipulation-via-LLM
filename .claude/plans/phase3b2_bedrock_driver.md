# Phase 3b.2: Bedrock client + step-by-step driver mode for the agent (brief for Codex)

Read CLAUDE.md ("Phase 3b"), `.claude/plans/phase3b_amp_agent.md`, and the code in
`llm_policy_maker/agent/`. Do NOT edit CLAUDE.md. Do not pip install. You have no network, and you
must make **no real API calls**.

**Never write AWS or Anthropic credentials into any file, log, test or report.** Refer only to the
AWS profile name `mujoco-sim`.

## Decided by the user (do not re-decide)
1. The agent reaches Claude through **Amazon Bedrock**, not the direct Anthropic API.
2. Routine testing never calls a paid API. Instead, **Claude Code or Codex acts as the policy**
   through a step-by-step driver mode. The real Bedrock loop runs only when the user asks.

## Part A: Bedrock client in `llm_loop.py` / `run.py`
- Build the client with the anthropic SDK's **Mantle** Bedrock client:
  `from anthropic import AnthropicBedrockMantle`, `AnthropicBedrockMantle(aws_region="us-east-1", ...)`.
  The client must use the AWS **profile** `mujoco-sim`. Inspect the installed SDK source in
  `.venv/Lib/site-packages/anthropic` to find the right constructor argument (e.g. `aws_profile`).
  If the constructor has no such argument, use a boto3/botocore session or set `AWS_PROFILE` only for
  the process. Region and profile come from CLI flags `--aws-profile` (default `mujoco-sim`) and
  `--aws-region` (default `us-east-1`).
- Model ID on Bedrock: `anthropic.claude-opus-5-5`, set by the `--model` flag.
- Server-side `fallbacks` / `server-side-fallback-*` betas are **not available on Bedrock**. Remove them
  from the Bedrock path. If the installed SDK has the client-side `BetaRefusalFallbackMiddleware` +
  `BetaFallbackState` (check the source), register them on the client with a fallback model flag
  (default `anthropic.claude-opus-4-8`). If it doesn't, keep the existing `stop_reason == "refusal"`
  handling and say so in the report.
- Keep everything else from Phase 3b: streaming, a strict + eager `run_python` tool, adaptive
  thinking, effort `high`, top-level ephemeral cache control, append-only history, all tool_results for
  a turn in one user message, and typed error handling. If any of these params is not accepted on the
  Bedrock client according to the SDK source, report it rather than guessing.
- The cost table stays configurable. Note in the report that Bedrock pricing differs from first-party
  pricing.
- `run.py`: provider is Bedrock. The direct Anthropic client path may be deleted. `--fake-script` still
  works offline.
- A test (offline) constructs the Bedrock client with a fake profile and region, sends no request, and
  checks that the request kwargs built for Bedrock contain no `fallbacks`/`betas` for server-side
  fallback.

## Part B: driver mode (`llm_policy_maker/agent/drive.py`)
The goal is that an external coding agent (Claude Code or Codex) can play the policy one step at a
time from the shell: it reads camera PNGs and results from disk, then submits the next Python step.
The commands:

```
python -m llm_policy_maker.agent.drive start  <object_id> --task lift|place_at [--variant default|vague|specific] --session sessions/<name>
python -m llm_policy_maker.agent.drive step   --session sessions/<name> --code-file step.py   (or code on stdin)
python -m llm_policy_maker.agent.drive status --session sessions/<name>
python -m llm_policy_maker.agent.drive finish --session sessions/<name> [--dataset datasets/<name>] [--policy-label claude-code]
```

- `start` writes `session.json` (object, task, variant, settings, the system prompt text the agent
  should follow) and prints the system prompt plus task instruction. It runs an initial `observe()` and
  writes its PNGs.
- **State persistence (Claude's choice: deterministic replay).** Each `step` rebuilds the env from
  `session.json` and replays every earlier accepted step's code, then runs the new code.
  - During replay, suppress side effects: no memory writes (`remember`/`save_skill`), no images
    written, no stdout echo.
  - After each step, store a hash of `qpos`/`qvel` in the session. On replay, verify every hash
    matches; if one diverges, fail loudly with the step number.
  - Only steps that ran (including ones that raised errors, like the LLM loop) are appended. A step
    whose code raises still counts as a step, because its partial motion happened.
  - If you find replay is not deterministic on this machine, stop and report. Do not switch to a
    long-running server without saying why.
- `step` output (stdout and `steps/NNN/result.json`): stdout, error text, sim time used/remaining, and
  absolute paths of any images produced (`observe()`/`show()`), saved as PNGs under `steps/NNN/`. These
  are exactly what the LLM loop would have sent as a tool_result, so the coding agent can Read the PNGs.
- `status` prints the step count, remaining budget, `done()` state, and the latest image paths.
- `finish` runs the privileged checker (after replay), prints the verdict, and records the episode into
  the LeRobot dataset with the same recorder.
  - Episode metadata gets `policy="driver"` plus `--policy-label`, the step codes as the transcript,
    and `model=None`, `cost=0`.
  - Record during the final replay, so the dataset frames are the real physics frames.
- The checker verdict and true object state must never be printed by `start`/`step`/`status`. They
  appear only in `finish`.
- Add `sessions/` to `.gitignore`.

## Verification you must run and report
- `tests/test_agent.py` extended (offline):
  - A driver session is driven through `start` -> several `step`s -> `finish`, via the Python API or a
    subprocess. It uses the same SDK-only lift script split across steps (the 40x40x60 mm box upload),
    and must reach checker PASS with a dataset episode written.
  - Replay determinism holds; the hash check passes.
  - A step that raises an error is recorded and replayed consistently.
  - Memory side effects do not duplicate on replay.
  - The Bedrock request-kwargs test from Part A.
- Regressions: `tests/test_upload.py`, `tests/test_pick_place.py`, and
  `python -m llm_policy_maker.skills.verify` still pass.
- Report: wall time per `step` as a function of step count (replay cost), files changed, the exact
  Bedrock client construction you used and the SDK source lines that justify it, and anything not
  done or that you disagree with.

Report to `.claude/plans/phase3b2_bedrock_driver_codex_report.md`.
