from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import Mock

from tools.analysis.face_tracker import FaceTracker
from tools.base_tool import ToolStatus


def test_missing_mediapipe_solutions_uses_opencv_fallback(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", ModuleType("mediapipe"))
    monkeypatch.setitem(sys.modules, "cv2", ModuleType("cv2"))

    input_path = tmp_path / "input.mp4"
    input_path.touch()

    tracker = FaceTracker()
    opencv_result = {
        "video_width": 1920,
        "video_height": 1080,
        "fps": 30.0,
        "duration_seconds": 1.0,
        "frame_count": 1,
        "face_detected_count": 0,
        "faces": [],
    }
    track_opencv = Mock(return_value=opencv_result)
    track_mediapipe = Mock()
    monkeypatch.setattr(tracker, "_track_opencv", track_opencv)
    monkeypatch.setattr(tracker, "_track_mediapipe", track_mediapipe)

    assert tracker.get_status() == ToolStatus.DEGRADED

    result = tracker.execute({"input_path": str(input_path)})

    assert result.success
    assert result.data["method"] == "opencv_haar"
    track_opencv.assert_called_once_with(input_path, 5)
    track_mediapipe.assert_not_called()


def _fake_tasks_mediapipe(monkeypatch):
    """Install a mediapipe stub that only has the Tasks API (no `solutions`)."""
    mp = ModuleType("mediapipe")
    tasks = ModuleType("mediapipe.tasks")
    python = ModuleType("mediapipe.tasks.python")
    vision = ModuleType("mediapipe.tasks.python.vision")
    vision.FaceDetector = object
    python.vision = vision
    tasks.python = python
    mp.tasks = tasks
    for name, mod in {
        "mediapipe": mp,
        "mediapipe.tasks": tasks,
        "mediapipe.tasks.python": python,
        "mediapipe.tasks.python.vision": vision,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "cv2", ModuleType("cv2"))


def _empty_result():
    return {
        "video_width": 1920,
        "video_height": 1080,
        "fps": 30.0,
        "duration_seconds": 1.0,
        "frame_count": 1,
        "face_detected_count": 0,
        "faces": [],
    }


def test_mediapipe_tasks_api_is_used_when_solutions_missing(tmp_path, monkeypatch):
    _fake_tasks_mediapipe(monkeypatch)
    input_path = tmp_path / "input.mp4"
    input_path.touch()

    tracker = FaceTracker()
    track_tasks = Mock(return_value=_empty_result())
    track_opencv = Mock()
    track_mediapipe = Mock()
    monkeypatch.setattr(tracker, "_track_mediapipe_tasks", track_tasks)
    monkeypatch.setattr(tracker, "_track_opencv", track_opencv)
    monkeypatch.setattr(tracker, "_track_mediapipe", track_mediapipe)

    assert tracker.get_status() == ToolStatus.AVAILABLE

    result = tracker.execute({"input_path": str(input_path)})

    assert result.success
    assert result.data["method"] == "mediapipe_tasks"
    track_tasks.assert_called_once_with(input_path, 5, 0.5, max_faces=1)
    track_opencv.assert_not_called()
    track_mediapipe.assert_not_called()


def test_mediapipe_tasks_failure_falls_back_to_opencv_and_says_why(tmp_path, monkeypatch):
    _fake_tasks_mediapipe(monkeypatch)
    input_path = tmp_path / "input.mp4"
    input_path.touch()

    tracker = FaceTracker()
    monkeypatch.setattr(
        tracker, "_track_mediapipe_tasks", Mock(side_effect=OSError("model download failed"))
    )
    track_opencv = Mock(return_value=_empty_result())
    monkeypatch.setattr(tracker, "_track_opencv", track_opencv)

    result = tracker.execute({"input_path": str(input_path)})

    assert result.success
    assert result.data["method"].startswith("opencv_haar")
    assert "model download failed" in result.data["method"]
    track_opencv.assert_called_once_with(input_path, 5)


def test_tasks_model_path_can_be_overridden(tmp_path, monkeypatch):
    model = tmp_path / "face.tflite"
    monkeypatch.setenv("OPENMONTAGE_FACE_MODEL", str(model))
    assert FaceTracker()._tasks_model_path() == model
    monkeypatch.delenv("OPENMONTAGE_FACE_MODEL")
    assert FaceTracker()._tasks_model_path().name == "blaze_face_short_range.tflite"
