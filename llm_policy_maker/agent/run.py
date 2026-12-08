"""Run a camera-driven Panda episode and write it to a LeRobot dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from .interpreter import Interpreter
from .llm_loop import FakeClient, bedrock_client, run_loop
from .recorder import EpisodeRecorder
from .sdk import AgentSDK
from .sim_env import AgentEnv
from .tasks import make_task, record_task_state


def run_episode(object_id, *, task_id="lift", variant="default", model="anthropic.claude-opus-5-5",
                effort="high", max_turns=30, dataset="datasets/amp", fake_script=None,
                client=None, max_sim_seconds=30, resolution=(640, 480),
                video_resolution=(256, 256), memory_dir="agent_memory", viewer=False,
                aws_profile="mujoco-sim", aws_region="us-east-1",
                fallback_model="anthropic.claude-opus-4-8"):
    task = make_task(task_id, variant)
    recorder = EpisodeRecorder(dataset, video_resolution)
    viewer_handle = None

    def hook(env, state, action):
        record_task_state(env)
        recorder.hook(env, state, action)
        if viewer_handle is not None:
            viewer_handle.sync()
            time.sleep(1/20)

    env = AgentEnv(object_id, resolution=resolution, video_resolution=video_resolution,
                   max_sim_seconds=max_sim_seconds, recorder_hook=hook,
                   target_xy=task.params.get("target_xy"))
    env.contact_history, env.place_history = [], []
    if viewer:
        import mujoco.viewer
        viewer_handle = mujoco.viewer.launch_passive(env.model, env.data)
    sdk = AgentSDK(env, memory_dir=memory_dir)
    interpreter = Interpreter(sdk)
    if client is None:
        if fake_script is not None:
            source = Path(fake_script).read_text(encoding="utf-8")
            client = FakeClient([block for block in source.split("# %%") if block.strip()])
        else:
            client = bedrock_client(aws_profile, aws_region, fallback_model)
    started = time.perf_counter()
    try:
        outcome = run_loop(client, interpreter, task, model=model, effort=effort, max_turns=max_turns)
        if not recorder.states:
            env.tick()
        check = task.check(env)
        metadata = {"success": check.success, "checker_reason": check.reason,
                    "metrics": check.metrics, "model": model, "effort": effort,
                    "turns": outcome.turns, "cost": outcome.cost, "object_id": object_id,
                    "instruction_variant": variant, "agent_reason": outcome.reason,
                    "agent_done": sdk.done_decision}
        path = recorder.finish(task, metadata, outcome.transcript)
        result = {"check": check, "loop": outcome, "path": path,
                  "sim_seconds": env.data.time-env.start_time,
                  "wall_seconds": time.perf_counter()-started, "ticks": env.ticks,
                  "render_seconds": env.render_seconds}
        return result
    finally:
        if viewer_handle is not None:
            viewer_handle.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_id")
    parser.add_argument("--task", choices=("lift", "place_at"), default="lift")
    parser.add_argument("--variant", choices=("default", "vague", "specific"), default="default")
    parser.add_argument("--model", default="anthropic.claude-opus-5-5")
    parser.add_argument("--aws-profile", default="mujoco-sim")
    parser.add_argument("--aws-region", default="us-east-1")
    parser.add_argument("--fallback-model", default="anthropic.claude-opus-4-8")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--dataset", default="datasets/amp")
    parser.add_argument("--fake-script")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    result = run_episode(args.object_id, task_id=args.task, variant=args.variant,
                         model=args.model, effort=args.effort, max_turns=args.max_turns,
                         dataset=args.dataset, fake_script=args.fake_script, viewer=args.viewer,
                         aws_profile=args.aws_profile, aws_region=args.aws_region,
                         fallback_model=args.fallback_model)
    for turn in result["loop"].transcript:
        print(f"turn {turn['turn']}: {turn['stop_reason']}, usage={turn['usage']}, errors="
              f"{[r['error'] for r in turn['results'] if r['error']]}")
    print(f"checker: {result['check'].success} {result['check'].reason} {result['check'].metrics}")
    print(f"cost=${result['loop'].cost:.6f}; dataset={result['path']}")


if __name__ == "__main__":
    main()
