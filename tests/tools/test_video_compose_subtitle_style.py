"""video_compose must accept the schema-valid edit_decisions.subtitles shape."""

from __future__ import annotations

from tools.video.video_compose import VideoCompose


def test_schema_valid_string_style_does_not_crash_and_flat_fields_apply():
    ed = {
        "subtitles": {
            "enabled": True,
            "style": "word-by-word",          # schema: display-style string
            "font": "Montserrat",
            "font_size": 40,
            "color": "&H00FFFFFF",
            "outline_color": "&H00000000",
            "background": "#00000088",
            "position": "top-center",
        }
    }
    r = VideoCompose._resolve_subtitle_style(None, ed, None)
    assert r["font"] == "Montserrat"
    assert r["font_size"] == 40
    assert r["primary_color"] == "&H00FFFFFF"
    assert r["outline_color"] == "&H00000000"
    assert r["back_color"] == "#00000088"
    assert r["alignment"] == 8


def test_legacy_dict_style_still_applies():
    ed = {"subtitles": {"style": {"font": "Arial", "font_size": 30}}}
    r = VideoCompose._resolve_subtitle_style(None, ed, None)
    assert (r["font"], r["font_size"]) == ("Arial", 30)


def test_no_subtitles_block_keeps_defaults():
    r = VideoCompose._resolve_subtitle_style(None, {"cuts": []}, None)
    assert r["font"] == "Inter" and r["alignment"] == 2


def test_explicit_style_still_wins():
    ed = {"subtitles": {"style": "sentence", "font": "Montserrat"}}
    r = VideoCompose._resolve_subtitle_style({"font": "Roboto"}, ed, None)
    assert r["font"] == "Roboto"


def _burned_paths(monkeypatch, tmp_path, subtitles):
    """Run _compose with run_command stubbed; return the ffmpeg -vf args used."""
    import shutil
    from pathlib import Path as _P

    src = tmp_path / "in.mp4"
    src.write_bytes(b"")
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    calls = []

    tool = VideoCompose()

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        out = _P(cmd[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")

    monkeypatch.setattr(tool, "run_command", fake_run)
    monkeypatch.setattr(tool, "_has_audio_stream", lambda p: True)
    ed = {"version": "1.0", "render_runtime": "ffmpeg",
          "cuts": [{"id": "c1", "source": str(src), "in_seconds": 0, "out_seconds": 1}],
          "subtitles": dict(subtitles, source=str(srt))}
    tool._compose({"edit_decisions": ed, "output_path": str(tmp_path / "out.mp4")})
    return [" ".join(map(str, c)) for c in calls]


def test_compose_does_not_burn_when_subtitles_disabled(tmp_path, monkeypatch):
    cmds = _burned_paths(monkeypatch, tmp_path, {"enabled": False})
    assert not any("subtitles=" in c for c in cmds)


def test_compose_burns_when_subtitles_enabled(tmp_path, monkeypatch):
    cmds = _burned_paths(monkeypatch, tmp_path, {"enabled": True})
    assert any("subtitles=" in c for c in cmds)


def test_hex_colors_become_ass_bgr():
    """#RRGGBB used to reach libass verbatim and render as black (seen in a real burn)."""
    s = VideoCompose._build_subtitle_style(
        {"primary_color": "#FFCC00", "outline_color": "#000000", "back_color": "#00000088"})
    assert "PrimaryColour=&H0000CCFF" in s
    assert "OutlineColour=&H00000000" in s
    assert "BackColour=&H77000000" in s      # CSS alpha 88 -> ASS alpha FF-88 = 77


def test_ass_colors_pass_through():
    s = VideoCompose._build_subtitle_style({"primary_color": "&H00FFFFFF"})
    assert "PrimaryColour=&H00FFFFFF" in s


def test_bad_color_is_still_sanitised():
    s = VideoCompose._build_subtitle_style({"primary_color": "#FFF'x"})
    assert "'" not in s


def test_schema_hex_fields_reach_force_style_as_ass():
    """End to end from the schema's flat hex fields: white text, translucent black box."""
    ed = {"subtitles": {"style": "sentence", "color": "#FFFFFF", "background": "#00000088"}}
    s = VideoCompose._build_subtitle_style(VideoCompose._resolve_subtitle_style(None, ed, None))
    assert "PrimaryColour=&H00FFFFFF" in s
    assert "BackColour=&H77000000" in s
    assert "#" not in s
