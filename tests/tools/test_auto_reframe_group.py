"""Group / active-speaker framing (auto_reframe framing_mode='group') and the
multi-face mouth_activity data it relies on (face_tracker max_faces > 1)."""

from __future__ import annotations

import numpy as np

from tools.analysis.face_tracker import FaceTracker
from tools.video.auto_reframe import AutoReframe

W, H, CROP = 1920, 1080, 1080


def _face(x, activity, w=0.1):
    return {"bbox": {"x": x, "y": 0.3, "width": w, "height": 0.2}, "confidence": 0.9, "mouth_activity": activity}


def _samples(rows, step=0.2):
    return [
        {"timestamp_seconds": round(i * step, 3), "bbox": row[0]["bbox"], "all_faces": row}
        for i, row in enumerate(rows)
    ]


def _centre(entry):
    return entry["bbox"]["x"] * W


def test_group_that_fits_is_centred_on_the_group():
    rows = [[_face(0.35, 0.0), _face(0.55, 0.0)]] * 5  # union 0.35..0.65 = 576 px
    out, info = AutoReframe()._group_targets(_samples(rows), W, H, CROP)
    assert info["everyone_fit_ratio"] == 1.0
    assert abs(_centre(out[0]) - 0.5 * W) < 1


def test_group_too_wide_follows_the_speaker_and_switches_after_hold():
    # Faces at 0.05 and 0.85 (too far apart for a 1080 px crop).
    # Right face talks for 2 s, then left face talks for 2 s.
    rows = [[_face(0.05, 0.0), _face(0.85, 0.05)]] * 10 + [[_face(0.05, 0.05), _face(0.85, 0.0)]] * 10
    out, info = AutoReframe()._group_targets(_samples(rows), W, H, CROP, hold_seconds=1.0)
    right, left = 0.9 * W, 0.1 * W
    assert info["everyone_fit_ratio"] == 0.0
    assert abs(_centre(out[3]) - right) < 1          # right is speaking
    assert abs(_centre(out[-1]) - left) < 1          # switched to left
    assert info["speaker_switches"] == 1


def test_brief_interjection_does_not_flap_the_frame():
    # Right face talks; left face makes a 0.4 s sound in the middle.
    rows = (
        [[_face(0.05, 0.0), _face(0.85, 0.05)]] * 8
        + [[_face(0.05, 0.2), _face(0.85, 0.0)]] * 2
        + [[_face(0.05, 0.0), _face(0.85, 0.05)]] * 8
    )
    out, info = AutoReframe()._group_targets(_samples(rows), W, H, CROP, hold_seconds=1.0)
    assert info["speaker_switches"] == 0
    assert all(abs(_centre(e) - 0.9 * W) < 1 for e in out)


def test_without_multi_face_data_group_mode_is_a_no_op():
    faces = [{"timestamp_seconds": 0.0, "bbox": {"x": 0.4, "y": 0.3, "width": 0.1, "height": 0.2}}]
    out, info = AutoReframe()._group_targets(faces, W, H, CROP)
    assert out == faces
    assert "note" in info


def test_mouth_activity_rises_only_for_the_moving_mouth():
    prev = np.zeros((200, 400, 3), dtype=np.uint8)
    cur = prev.copy()
    # Face A (left) mouth region changes; face B (right) is identical.
    cur[150:170, 70:130] = 255
    kps_a = [(0.15, 0.45), (0.35, 0.45), (0.25, 0.6), (0.25, 0.8)]
    kps_b = [(0.65, 0.45), (0.85, 0.45), (0.75, 0.6), (0.75, 0.8)]
    faces = FaceTracker()._all_faces(
        [((0.55, 0.3, 0.4, 0.6), 0.9, kps_b), ((0.05, 0.3, 0.4, 0.6), 0.8, kps_a)],
        cur, prev,
    )
    assert [f["bbox"]["x"] for f in faces] == [0.05, 0.55]  # sorted left to right
    assert faces[0]["mouth_activity"] > 0.05
    assert faces[1]["mouth_activity"] == 0.0


def test_mouth_activity_is_none_without_a_previous_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    faces = FaceTracker()._all_faces([((0.2, 0.2, 0.5, 0.5), 0.9, [])], frame, None)
    assert faces[0]["mouth_activity"] is None


def test_result_names_the_face_detector(tmp_path, monkeypatch):
    """A silent fallback to the weak detector (no multi-face data) must be visible to the caller."""
    import json
    from tools.analysis.face_tracker import FaceTracker
    from tools.base_tool import ToolResult
    from tools.video.auto_reframe import AutoReframe
    out = tmp_path / "f.json"
    out.write_text(json.dumps({"faces": []}), encoding="utf-8")
    monkeypatch.setattr(FaceTracker, "execute", lambda self, i: ToolResult(
        success=True, data={"output": str(out), "method": "opencv_haar (mediapipe_tasks failed: x)"}))
    monkeypatch.setattr(FaceTracker, "get_status", lambda self: type("S", (), {"name": "AVAILABLE"})())
    t = AutoReframe()
    t._get_face_data({"framing_mode": "group"}, tmp_path / "v.mp4", 30.0)
    assert t._face_detector.startswith("opencv_haar")
