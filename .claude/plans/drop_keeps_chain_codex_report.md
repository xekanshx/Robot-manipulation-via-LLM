# Drop keeps chain: Codex report

## Files changed

- `llm_policy_maker/bench.py`: preserve the first pre-chat bench file as `bench_snapshot.json` on a successful chained Drop; save all settled poses from the run-based settle; restore and consume the snapshot under the bench lock.
- `llm_policy_maker/placement.py`: accept an optional instance list for settling.
- `llm_policy_maker/app.py`: accept `continue_from`, reuse `_continued_bench` and its stale-chain note, expose snapshot state and the restore endpoint.
- `llm_policy_maker/web/app.js`: send `chainFrom` on Drop, show the chain note, track snapshot state, and make Reset scene restore it.
- `tests/test_bench.py`, `tests/test_drop_chain.py`: cover plain Drop, chained settle poses, first and later snapshots, stale-chain fallback, restore, and missing-snapshot 404.

## Verification

- `.venv\Scripts\python.exe -m pytest tests`: **127 passed in 115.66s**.
- After a final assertion tightening, `.venv\Scripts\python.exe -m pytest tests/test_bench.py tests/test_drop_chain.py -q`: **3 passed in 7.15s**.
- `node --check llm_policy_maker/web/app.js`: **passed** (exit 0, no output).
- `git diff --check`: **passed** (exit 0; Git printed only existing line-ending conversion warnings).

## Not done / disagreements

- No manual browser click-check was performed; repository guidance assigns visual UI checks to the user.
- No disagreement with the brief's design. No `CLAUDE.md`, `docs/`, `uploads/`, or `inference/` data was edited.
