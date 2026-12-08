"""Minimal appendable LeRobot v2.1 episode writer."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 20
CAMERAS = ("cam_left", "cam_right", "cam_wrist")


def _features(width, height):
    feature = {
        "observation.state": {"dtype": "float32", "shape": [8], "names": ["joints", "gripper"]},
        "action": {"dtype": "float32", "shape": [8], "names": ["joints", "gripper"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    }
    for cam in CAMERAS:
        feature[f"observation.images.{cam}"] = {"dtype": "video", "shape": [height, width, 3],
            "names": ["height", "width", "channel"], "video_info": {"video.fps": FPS,
            "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
            "has_audio": False}}
    return feature


def _read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, default=_json_default)+"\n")


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {"min": np.min(values, axis=0).tolist(),
            "max": np.max(values, axis=0).tolist(),
            "mean": np.mean(values, axis=0).tolist(),
            "std": np.std(values, axis=0).tolist(),
            "count": [len(values)] * (values.shape[1] if values.ndim == 2 else 1)}


class EpisodeRecorder:
    def __init__(self, root, video_resolution=(256, 256)):
        self.root = Path(root)
        self.video_resolution = tuple(video_resolution)
        self.features = _features(*self.video_resolution)
        self.info_path = self.root / "meta/info.json"
        if self.info_path.exists():
            self.info = json.loads(self.info_path.read_text(encoding="utf-8"))
            if self.info["features"] != self.features or self.info["fps"] != FPS:
                raise ValueError("dataset features/fps differ; use another dataset root")
        else:
            self.info = {"codebase_version": "v2.1", "robot_type": "franka_panda",
                "total_episodes": 0, "total_frames": 0, "total_tasks": 0,
                "total_videos": 0, "total_chunks": 1, "chunks_size": 1000, "fps": FPS,
                "splits": {"train": "0:0"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": self.features}
        self.states = []
        self.actions = []
        self.frames = {cam: [] for cam in CAMERAS}

    def hook(self, env, state, action):
        self.states.append(state.copy())
        self.actions.append(action.copy())
        for cam in CAMERAS:
            self.frames[cam].append(env.render(cam, resolution=self.video_resolution))

    def finish(self, task, metadata, transcript):
        episode = self.info["total_episodes"]
        frame_count = len(self.states)
        if not frame_count:
            # Preserve failed/refused zero-motion episodes as one observed frame.
            raise ValueError("episode has no control frames")
        tasks_path = self.root / "meta/tasks.jsonl"
        tasks = _read_jsonl(tasks_path)
        instructions = [t["task"] for t in tasks]
        if task.instruction in instructions:
            task_index = instructions.index(task.instruction)
        else:
            task_index = len(tasks)
            _append_jsonl(tasks_path, {"task_index": task_index, "task": task.instruction})
            self.info["total_tasks"] += 1
        base = self.info["total_frames"]
        schema = pa.schema([
            pa.field("observation.state", pa.list_(pa.float32(), 8)),
            pa.field("action", pa.list_(pa.float32(), 8)),
            pa.field("timestamp", pa.float32()), pa.field("frame_index", pa.int64()),
            pa.field("episode_index", pa.int64()), pa.field("index", pa.int64()),
            pa.field("task_index", pa.int64()), pa.field("next.done", pa.bool_()),
        ])
        columns = [self.states, self.actions, np.arange(frame_count, dtype=np.float32)/FPS,
                   list(range(frame_count)), [episode]*frame_count, list(range(base, base+frame_count)),
                   [task_index]*frame_count, [False]*(frame_count-1)+[True]]
        table = pa.Table.from_arrays([pa.array(v, type=f.type) for v, f in zip(columns, schema)], schema=schema)
        chunk = episode//1000
        data_path = self.root / self.info["data_path"].format(episode_chunk=chunk, episode_index=episode)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data_path)
        for cam in CAMERAS:
            video_path = self.root / self.info["video_path"].format(episode_chunk=chunk,
                              episode_index=episode, video_key=f"observation.images.{cam}")
            video_path.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(str(video_path), fps=FPS, codec="libx264", macro_block_size=16) as writer:
                for frame in self.frames[cam]:
                    writer.append_data(frame)
        row = {"episode_index": episode, "tasks": [task.instruction], "length": frame_count,
               **metadata}
        _append_jsonl(self.root/"meta/episodes.jsonl", row)
        _append_jsonl(self.root/"meta/episodes_stats.jsonl", {"episode_index": episode,
                      "stats": {"observation.state": _stats(self.states),
                                "action": _stats(self.actions),
                                "timestamp": _stats(np.arange(frame_count)/FPS)}})
        transcript_path = self.root/f"meta/agent/episode_{episode:06d}.json"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(json.dumps(transcript, indent=2, default=_json_default), encoding="utf-8")
        self.info["total_episodes"] += 1
        self.info["total_frames"] += frame_count
        self.info["total_videos"] += len(CAMERAS)
        self.info["total_chunks"] = max(1, chunk+1)
        self.info["splits"] = {"train": f"0:{self.info['total_episodes']}"}
        self.info_path.parent.mkdir(parents=True, exist_ok=True)
        self.info_path.write_text(json.dumps(self.info, indent=2), encoding="utf-8")
        return data_path


def filter_successful(src, dst):
    """Export successful episodes to a renumbered LeRobot dataset."""
    src, dst = Path(src), Path(dst)
    if dst.exists() and any(dst.iterdir()):
        raise ValueError("destination dataset must be empty")
    info = json.loads((src/"meta/info.json").read_text(encoding="utf-8"))
    rows = [r for r in _read_jsonl(src/"meta/episodes.jsonl") if r.get("success")]
    source_stats = {r["episode_index"]: r for r in _read_jsonl(src/"meta/episodes_stats.jsonl")}
    tasks = _read_jsonl(src/"meta/tasks.jsonl")
    dst.mkdir(parents=True, exist_ok=True)
    for new_i, row in enumerate(rows):
        old_i = row["episode_index"]
        old_chunk, new_chunk = old_i//1000, new_i//1000
        source = src/info["data_path"].format(episode_chunk=old_chunk, episode_index=old_i)
        target = dst/info["data_path"].format(episode_chunk=new_chunk, episode_index=new_i)
        target.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(source)
        table = table.set_column(table.schema.get_field_index("episode_index"), "episode_index", pa.array([new_i]*len(table)))
        previous = sum(r["length"] for r in rows[:new_i])
        table = table.set_column(table.schema.get_field_index("index"), "index",
                                 pa.array(range(previous, previous+len(table)), type=pa.int64()))
        pq.write_table(table, target)
        for cam in CAMERAS:
            key = f"observation.images.{cam}"
            source = src/info["video_path"].format(episode_chunk=old_chunk, episode_index=old_i, video_key=key)
            target = dst/info["video_path"].format(episode_chunk=new_chunk, episode_index=new_i, video_key=key)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        transcript = src/f"meta/agent/episode_{old_i:06d}.json"
        target = dst/f"meta/agent/episode_{new_i:06d}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(transcript, target)
        row["episode_index"] = new_i
        _append_jsonl(dst/"meta/episodes.jsonl", row)
        stats = dict(source_stats[old_i])
        stats["episode_index"] = new_i
        _append_jsonl(dst/"meta/episodes_stats.jsonl", stats)
    for task in tasks:
        _append_jsonl(dst/"meta/tasks.jsonl", task)
    (dst/"meta").mkdir(parents=True, exist_ok=True)
    for name in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
        (dst/"meta"/name).touch(exist_ok=True)
    info["total_episodes"] = len(rows)
    info["total_frames"] = sum(r["length"] for r in rows)
    info["total_videos"] = len(rows)*len(CAMERAS)
    info["total_chunks"] = max(1, (len(rows)+999)//1000)
    info["splits"] = {"train": f"0:{len(rows)}"}
    info["total_tasks"] = len(tasks)
    (dst/"meta/info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return len(rows)
