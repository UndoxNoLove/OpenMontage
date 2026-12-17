"""auto_reframe must place dynamic crop positions at the detections' real times."""

from __future__ import annotations

from pathlib import Path

from tools.base_tool import ToolResult
from tools.video.auto_reframe import AutoReframe


def _capture_sendcmd(monkeypatch, tool):
    captured = {}

    def fake_run(cmd, timeout=None):
        vf = cmd[cmd.index("-vf") + 1]
        path = vf.split("sendcmd=f='", 1)[1].split("'", 1)[0]
        captured["text"] = Path(path).read_text(encoding="utf-8")

    monkeypatch.setattr(tool, "run_command", fake_run)
    return captured


def test_dynamic_crop_uses_detection_timestamps(tmp_path, monkeypatch):
    tool = AutoReframe()
    captured = _capture_sendcmd(monkeypatch, tool)
    # Sparse detections: faces at 0.0 s, 0.2 s and then only at 3.0 s.
    r = tool._render_dynamic_crop(
        tmp_path / "in.mp4", tmp_path / "out.mp4",
        [0, 10, 500], [0, 0, 0], 608, 1080, 1080, 1920, 30.0, "libx264", 18,
        timestamps=[0.0, 0.2, 3.0],
    )
    assert r.success
    assert "3.000 [enter] crop x 500;" in captured["text"]


def test_dynamic_crop_without_timestamps_keeps_even_spacing(tmp_path, monkeypatch):
    tool = AutoReframe()
    captured = _capture_sendcmd(monkeypatch, tool)
    r = tool._render_dynamic_crop(
        tmp_path / "in.mp4", tmp_path / "out.mp4",
        [0, 10, 500], [0, 0, 0], 608, 1080, 1080, 1920, 30.0, "libx264", 18,
    )
    assert r.success
    assert "0.400 [enter] crop x 500;" in captured["text"]
