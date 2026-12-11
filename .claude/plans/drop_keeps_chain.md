# Brief: Drop in a chat keeps the robot's results (with undo)

## Read first
- `CLAUDE.md`; `docs/ARCHITECTURE.md` section "Chained commands (2026-12-11)"; `docs/DECISIONS.md` entry
  2026-12-11 "the scene follows the commands within a chat".
- Code: `llm_policy_maker/bench.py`, `llm_policy_maker/placement.py` (`settle_bench`),
  `llm_policy_maker/app.py` (`/api/bench/instances/{iid}/drop`), `llm_policy_maker/inference.py`
  (`_continued_bench`, `create_command`), `llm_policy_maker/web/app.js` (`chainFrom`, `resetScene`,
  `els.placeDrop` handler, `load()`).
- Hard rules: do not edit CLAUDE.md or docs/ (Claude updates them); no `pip install` (no network);
  do not touch `uploads/bench.json` or anything under `uploads/` / `inference/` outside tests (tests use
  tmp dirs / monkeypatch like the existing `tests/test_bench.py`, `tests/test_inference.py`).
  The worktree has many uncommitted changes from other work: only edit what this brief needs.

## Bug (user, 2026-12-11)
The robot placed several objects into a cup, one command after another (chained commands). The user
then dragged one far object closer with the placement gizmo and clicked **Drop**. Every object the robot
had put in the cup jumped back out.
Cause: `settle_bench` builds from `bench.placeable_instances()` (the saved `uploads/bench.json`), which
never contains the runs' results (they live only in the last command's `final_bench`). `save_settle`
then writes that over the saved table, which also changes `bench.revision()` and breaks the chain.

## Decision (user, 2026-12-11; do not re-decide)
"Keep run + undo": **Drop in the middle of a chat starts from where the last run left the objects and
saves that as the table, so the chain continues. The pre-chat layout is kept as a snapshot, and Reset
scene restores it.**

## Design (Claude's; follow it, argue in the report if you disagree)
1. **Drop request** (`BenchDropRequest`) gets optional `continue_from: str | None`. The browser sends
   `chainFrom` there.
2. **Server, drop with `continue_from`:** resolve the base table with the same rules as
   `inference._continued_bench(continue_from, bench.revision())` (reuse it, or factor a shared helper).
   If it returns a bench: filter to instances still in `bench.placeable_instances()` (by iid, as
   `create_command` does), and settle from those instances (their `settled` poses = the run's end
   poses) with the dragged instance overridden by the placement. If it returns None (not found / not
   finished / table edited), fall back to today's behaviour and put the note in the response
   (`"chain_note"`), which the browser shows in the place status.
   `settle_bench(robot, iid, placement, instances=None)`: new optional `instances` argument; None = today.
3. **Saving a chained Drop (only when status == "settled"):** before writing, if no snapshot exists,
   copy the current `uploads/bench.json` content to `uploads/bench_snapshot.json` (the pre-chat layout;
   the oldest snapshot is kept on later chained drops). Then write the full instance list: every
   instance of the settle base gets its new settled pose, the target also gets its new `placement`.
   Instances in bench.json but not in the base (e.g. not placeable) stay as they were. Do this under
   `bench._LOCK`. New function in bench.py, e.g. `save_chained_settle(base, target_iid, placement, poses)`.
   A non-chained Drop keeps using `save_settle` unchanged and does not create a snapshot.
4. **Restore:** `bench.has_snapshot() -> bool`, `bench.restore_snapshot() -> list[dict]` (writes the
   snapshot back to bench.json, deletes the snapshot file; FileNotFoundError if none).
   Endpoints: `GET /api/bench` also returns `"has_snapshot": bool`; `POST /api/bench/restore`
   (404 if no snapshot) returns `{"instances": ...}`. Library objects deleted since are handled the same
   way as today (placeable_instances filters them at load).
5. **Browser (`web/app.js`):**
   - Drop sends `continue_from: chainFrom`.
   - After a settled drop, `load()` runs as today (it clears `chainFrom`; that is right, because the saved
     table now is the run's state, so the next command starts from it).
   - Track `hasSnapshot` from `/api/bench` (or from the drop/load responses; your choice, keep it simple).
   - **Reset scene:** if a snapshot exists, `POST /api/bench/restore`, then `load()`, and the chat message
     says "Scene reset to the table from before the robot's runs." Otherwise today's client-only
     behaviour and message. Keep the button's existing guards (no reset while a command runs, if any).
6. Snapshot lifetime: it stays until Reset scene restores it (survives page reloads). Other table edits
   (add/remove instance, per-instance reset, plain drop) leave it alone. Restoring therefore also undoes
   instances added after it; that is accepted.

## Non-goals
- No change to how commands chain, to `final_bench`, or to the skills.
- No new UI controls beyond the Reset scene behaviour.

## Verification (run and report output)
- New tests (e.g. in `tests/test_bench.py` and/or a new `tests/test_drop_chain.py`, using tmp upload/inference
  dirs): (a) a chained drop starts from `final_bench` poses: a non-target instance keeps its run pose (not
  its saved pose) after the settle, within a few mm; (b) the snapshot is created on the first chained drop
  only and equals the pre-chat bench.json; (c) a second chained drop keeps the first snapshot;
  (d) restore writes it back and deletes it; 404 when none; (e) a stale `continue_from` (table edited)
  falls back to the saved table and returns a `chain_note`; (f) a plain drop still behaves as before and
  makes no snapshot. Use the cheapest robot/objects the existing tests use; the endpoint tests can go
  through FastAPI's TestClient as other tests do.
- Regressions: `.venv\Scripts\python.exe -m pytest tests` (report pass/fail counts; name any failure that
  also fails without your change).
- `node --check llm_policy_maker/web/app.js`.

## Report
Write `.claude/plans/drop_keeps_chain_codex_report.md`: files changed, test output, anything not done,
disagreements with this design (argued, not silently applied).
