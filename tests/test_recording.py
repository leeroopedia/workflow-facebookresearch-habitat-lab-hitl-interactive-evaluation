"""Tests for recording and serialization utilities."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.recording.step_recorder import NullRecorder, StepRecorder
from src.recording.session_recorder import SessionRecorder
from src.recording.serialize_utils import (
    convert_to_json_friendly,
    load_json_gzip,
    save_as_json_gzip,
)


class TestStepRecorder:
    def test_record_and_finish(self) -> None:
        rec = StepRecorder()
        rec.record("action", [1, 2])
        rec.record("reward", 0.5)
        rec.finish_step()
        assert rec.num_steps == 1
        assert rec.steps[0]["action"] == [1, 2]
        assert rec.steps[0]["reward"] == 0.5

    def test_reset_clears(self) -> None:
        rec = StepRecorder()
        rec.record("x", 1)
        rec.finish_step()
        rec.reset()
        assert rec.num_steps == 0

    def test_null_recorder_is_noop(self) -> None:
        rec = NullRecorder()
        rec.record("x", 1)
        rec.finish_step()
        rec.reset()
        nested = rec.get_nested_recorder("sub")
        nested.record("y", 2)


class TestSessionRecorder:
    def test_episode_lifecycle(self) -> None:
        sr = SessionRecorder()
        sr.start_episode(episode_index=0, episode_id="ep_0")
        sr.record_frame()
        sr.record_frame()
        sr.end_episode(finished=True, task_percent_complete=0.8)

        episodes = sr.get_episode_records()
        assert len(episodes) == 1
        assert episodes[0].frame_count == 2
        assert episodes[0].task_percent_complete == 0.8


class TestSerializeUtils:
    def test_convert_numpy(self) -> None:
        arr = np.array([1.0, 2.0, 3.0])
        result = convert_to_json_friendly(arr)
        assert result == [1.0, 2.0, 3.0]

    def test_json_gzip_roundtrip(self, tmp_path: Path) -> None:
        data = {"key": "value", "numbers": [1, 2, 3]}
        filepath = tmp_path / "test.json.gz"
        save_as_json_gzip(data, filepath)
        loaded = load_json_gzip(filepath)
        assert loaded == data
