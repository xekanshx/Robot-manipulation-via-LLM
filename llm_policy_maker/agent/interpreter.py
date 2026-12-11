"""Persistent Python namespace for model-authored code."""
from __future__ import annotations

import contextlib
import io
import sys
import time
import traceback

import numpy as np

from .sdk import MotionRefused
from llm_policy_maker.learned_skills import SkillRejected


class Interpreter:
    def __init__(self, sdk, *, stdout_limit=10000, wall_limit=120.0, library_source=None):
        self.sdk = sdk
        self.stdout_limit = stdout_limit
        self.wall_limit = wall_limit
        self.namespace = {"np": np, "MotionRefused": MotionRefused, "SkillRejected": SkillRejected,
                          "skill_gate": sdk.skill_gate, **sdk.namespace()}
        library = sdk.memory_dir / "library.py"
        if library_source is None and library.exists():
            library_source = library.read_text(encoding="utf-8")
        if library_source:
            exec(compile(library_source, str(library), "exec"), self.namespace)

    def run(self, code: str):
        output = io.StringIO()
        error = None
        self.sdk.images.clear()
        deadline = time.monotonic() + self.wall_limit

        def guard(frame, event, arg):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Python call exceeded {self.wall_limit:g} s")
            return guard

        previous = sys.gettrace()
        try:
            with contextlib.redirect_stdout(output):
                sys.settrace(guard)
                exec(compile(code, "<agent>", "exec"), self.namespace)
        except MotionRefused as exc:
            error = f"MotionRefused: {exc}"
        except SkillRejected as exc:
            error = f"SkillRejected: {exc}"
        except BaseException:
            error = traceback.format_exc()
        finally:
            sys.settrace(previous)
        stdout = output.getvalue()
        if len(stdout) > self.stdout_limit:
            stdout = stdout[:self.stdout_limit] + f"\n[stdout truncated at {self.stdout_limit} characters]"
        return {"stdout": stdout, "error": error, "images": list(self.sdk.images)}
