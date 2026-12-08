# Phase 3b.2 implementation report (2026-12-08)

## Implemented

- `llm_policy_maker/agent/llm_loop.py`: Mantle Bedrock client factory, client-side refusal fallback middleware, Bedrock request builder, adaptive thinking, and no server-side fallback fields. The existing streaming tool loop, append-only history, grouped tool results, typed errors, and configurable price table remain.
- `llm_policy_maker/agent/run.py`: Bedrock is the live provider; `--aws-profile` defaults to `mujoco-sim`, `--aws-region` to `us-east-1`, `--model` to `anthropic.claude-opus-5-5`, and `--fallback-model` to `anthropic.claude-opus-4-8`. `--fake-script` remains offline.
- `llm_policy_maker/agent/drive.py`: `start`, `step`, `status`, and `finish` shell commands. Session state, step code/results, PNGs, replay hashes, and the system prompt are stored under the chosen session path. `finish` records a LeRobot episode with `policy="driver"`, the policy label, step transcript, `model=null`, and `cost=0`.
- `llm_policy_maker/agent/sdk.py` and `interpreter.py`: replay can suppress memory writes and image capture and uses the library snapshot taken at session start. Normal agent behavior remains enabled by default.
- `tests/test_agent.py`: offline Bedrock construction/request test and a four-step lift driver test that includes an exception step, hash validation, memory-write deduplication, and dataset metadata checks.
- `.gitignore`: added `sessions/`. Other credential ignore entries already present in the working tree were left intact.

No credentials were written or logged. No network, paid API, or package installation was used. `CLAUDE.md` was not edited.

## Bedrock SDK evidence

The installed SDK's `.venv/Lib/site-packages/anthropic/lib/bedrock/_mantle.py` defines `AnthropicBedrockMantle.__init__` at lines 167–187, including `aws_region` (173), `aws_profile` (174), and `middleware` (186). Lines 189–200 pass the profile and region into configuration resolution; lines 215–222 retain them on the client. The construction used is:

```python
AnthropicBedrockMantle(
    aws_profile=aws_profile,
    aws_region=aws_region,
    middleware=[BetaRefusalFallbackMiddleware([{"model": fallback_model}], betas=())],
)
```

The SDK exposes the fallback classes from `anthropic.lib.middleware.__init__.py`. `_fallbacks.py` lines 106–113 say middleware applies only to beta Messages requests; lines 161–175 document `BetaFallbackState`; lines 178–195 define its configuration. `betas=()` disables its default fallback-credit beta header, which is not established as available on Bedrock. The loop uses `client.beta.messages.stream` with a shared fallback state and retains explicit `stop_reason == "refusal"` handling. Without a credit token, fallback for a refusal after partial output may be unavailable; no live Bedrock behavior was tested.

The installed beta `messages.stream` signature in `resources/beta/messages/messages.py` lines 2006–2033 accepts the Python parameters `cache_control`, `output_config`, `thinking`, `tool_choice`, and `tools`. The request contains no `fallbacks` or `betas` server-side fallback parameters. SDK acceptance of these parameters does not establish that the Bedrock service accepts every combination; this remains untested without a real request.

The configurable cost table is still the existing first-party estimate. Bedrock pricing differs, so live cost estimates need a Bedrock-specific table.

## Verification

- `.venv/Scripts/python.exe -m pytest tests/test_agent.py tests/test_upload.py tests/test_pick_place.py -q`: **20 passed** in 60.26 s.
- `.venv/Scripts/python.exe -m llm_policy_maker.skills.verify --out verify_out`: **PASS**; tube rise 97.9 mm, rack movement 0.1 mm, final TH/FF/MF/RF contacts.
- Focused driver test: **PASS**; four steps, checker lift PASS, dataset episode written. Replay hash and error checks pass. Tampering with the second stored hash raises a step-2 divergence error. A `remember` and `save_skill` before an intentional exception each appear once after replay.
- Measured step wall times for 0, 1, 2, and 3 prior steps: **0.368, 0.272, 0.334, 0.537 s**, respectively, in the focused local run. These include environment rebuild, replay, new code, and PNG creation. The short run is noisy; replay cost grows with prior motion and rendering.
- Offline constructor test made a Mantle client with a fake profile and region and sent no request.

## Limits and disagreement

- A live Bedrock call was intentionally not made. In particular, model availability and Bedrock support for adaptive thinking, eager tool input, top-level cache control, and client-side fallback cannot be confirmed from the installed SDK alone.
- The interpreter remains in-process as in Phase 3b. A coding agent with arbitrary Python can inspect internal simulation state despite the prompt's camera-only policy; driver output does not add privileged checker state to `start`, `step`, or `status`.
- Deterministic replay was verified for the scripted box episode and the current machine, not for every possible model-written program. Code that reads wall time, randomness, external files, or process state can diverge and will fail at the first mismatched step hash.
