"""cut_snap moves transcript-timed cut points onto real pauses."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.video.cut_snap import CutSnap, remap_srt, snap_point

HOP = 0.01


def envelope(spans: list[tuple[float, float, float]], t0: float, t1: float,
             floor: float = -45.0) -> list[float]:
    """Loudness frames: ``floor`` everywhere except (start, end, dB) spans."""
    out = []
    for i in range(int(round((t1 - t0) / HOP))):
        t = t0 + i * HOP
        out.append(next((db for a, b, db in spans if a <= t < b), floor))
    return out


# Real shape measured on a talking-head clip: "...então eu falei" | pause | "ahh" |
# pause | "vai ter a final do Miss Universo". The transcript put the sentence at 309.8,
# which is inside the "ahh".
OPENING = [(308.75, 309.2, -18.0), (309.6, 309.9, -17.0), (310.2, 311.6, -18.0)]


def test_in_point_skips_stray_filler_between_pauses():
    lv = envelope(OPENING, 308.9, 310.7)
    move = snap_point(lv, 308.9, HOP, 309.8, "in", window=0.6, min_pause=0.1, pad=0.06)
    assert move["confidence"] == "pause"
    assert 309.95 <= move["to"] < 310.2  # after the "ahh", before the sentence


def test_in_point_too_early_also_lands_after_filler():
    lv = envelope(OPENING, 308.6, 310.4)
    move = snap_point(lv, 308.6, HOP, 309.5, "in", window=0.6, min_pause=0.1, pad=0.06)
    assert 309.95 <= move["to"] < 310.2


def test_out_point_waits_for_last_word():
    # "...a chave virou" ends 384.33, pause, next phrase from 384.5.
    lv = envelope([(382.0, 384.33, -11.0), (384.5, 386.0, -14.0)], 383.0, 384.9)
    move = snap_point(lv, 383.0, HOP, 383.8, "out", window=0.6, min_pause=0.1, pad=0.06)
    assert move["confidence"] == "pause"
    assert 384.33 <= move["to"] <= 384.5


def test_noisy_window_is_left_alone_and_flagged():
    lv = [-20.0 + (3.0 if (i // 7) % 2 else 0.0) for i in range(180)]  # music under voice
    move = snap_point(lv, 100.0, HOP, 100.9, "out", window=0.6, min_pause=0.1, pad=0.06)
    assert move["confidence"] == "noisy"
    assert move["to"] == 100.9


def test_continuous_speech_falls_back_to_quietest_frame_as_weak():
    spans = [(10.0, 10.8, -12.0), (10.8, 10.86, -24.0), (10.86, 12.0, -12.0)]
    lv = envelope(spans, 9.5, 11.6, floor=-45.0)
    lv[:30] = [-45.0] * 30  # a floor far away gives contrast, but no pause near the target
    move = snap_point(lv, 9.5, HOP, 10.9, "out", window=0.3, min_pause=0.1, pad=0.06)
    assert move["confidence"] == "weak"
    assert 10.8 <= move["to"] < 10.86


def test_srt_follows_the_new_in_point():
    srt = "1\n00:00:00,000 --> 00:00:01,800\nvai ter a final\n\n2\n00:00:72,000 --> 00:00:74,000\nfim\n"
    srt = srt.replace("00:00:72,000", "00:01:12,000").replace("00:00:74,000", "00:01:14,000")
    old = [{"in_seconds": 309.8, "out_seconds": 383.8}]
    new = [{"in_seconds": 310.14, "out_seconds": 384.39}]
    out = remap_srt(srt, old, new)
    assert "00:00:00,000 --> 00:00:01,460" in out  # clamped at the new start
    assert "00:01:11,660 --> 00:01:13,660" in out  # same source moment, earlier on screen


def test_srt_drops_cue_outside_new_cut():
    srt = "1\n00:00:00,000 --> 00:00:00,300\nah\n\n2\n00:00:00,400 --> 00:00:02,000\nvai ter\n"
    out = remap_srt(srt, [{"in_seconds": 309.8, "out_seconds": 320}],
                    [{"in_seconds": 310.14, "out_seconds": 320}])
    assert out.count("-->") == 1
    assert out.startswith("1\n00:00:00,060 --> 00:00:01,660\nvai ter")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="native FFmpeg required")
def test_tool_rewrites_edit_and_subtitles_on_real_audio(tmp_path: Path):
    # tone 0-1.0 | silence | short burst 1.3-1.6 | silence | tone 1.9-4.0
    src = tmp_path / "talk.wav"
    expr = "if(between(t,0,1)+between(t,1.3,1.6)+between(t,1.9,4),0.4*sin(2*PI*440*t),0)"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"aevalsrc='{expr}':s=16000:d=4.5", str(src)], check=True)
    project = tmp_path / "proj"
    (project / "artifacts").mkdir(parents=True)
    (project / "subs.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nvai\n", encoding="utf-8")
    ed = {"version": "1.0", "cuts": [{"id": "a", "source": str(src), "in_seconds": 1.5,
                                      "out_seconds": 3.7}],
          "subtitles": {"enabled": True, "source": "subs.srt"}}
    path = project / "artifacts" / "edit_decisions.json"
    path.write_text(json.dumps(ed), encoding="utf-8")

    result = CutSnap().execute({"edit_decisions_path": str(path)})

    assert result.success, result.error
    cut = json.loads(path.read_text(encoding="utf-8"))["cuts"][0]
    assert 1.6 < cut["in_seconds"] < 1.9      # past the burst, before the tone
    assert 4.0 <= cut["out_seconds"] <= 4.1  # held until the tone ends
    assert result.data["needs_review"] == []
    assert (path.with_suffix(".pre-snap.json")).exists()
    assert (project / "subs.srt.pre-snap").exists()


def test_tool_keeps_a_plain_note_already_in_metadata(tmp_path: Path):
    # An edit agent wrote metadata.cut_snap as a string; the tool used to crash on .append()
    # after it had already retimed the subtitles, so a rerun shifted them twice.
    src = tmp_path / "talk.wav"
    expr = "if(between(t,0,1)+between(t,1.3,1.6)+between(t,1.9,4),0.4*sin(2*PI*440*t),0)"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"aevalsrc='{expr}':s=16000:d=4.5", str(src)], check=True)
    project = tmp_path / "proj"
    (project / "artifacts").mkdir(parents=True)
    srt = project / "subs.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nvai\n", encoding="utf-8")
    ed = {"version": "1.0", "cuts": [{"id": "a", "source": str(src), "in_seconds": 1.5, "out_seconds": 3.7}],
          "subtitles": {"enabled": True, "source": "subs.srt"},
          "metadata": {"cut_snap": "Apply cut_snap downstream."}}
    path = project / "artifacts" / "edit_decisions.json"
    path.write_text(json.dumps(ed), encoding="utf-8")

    first = CutSnap().execute({"edit_decisions_path": str(path)})
    assert first.success, first.error
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["metadata"]["cut_snap"][0] == {"note": "Apply cut_snap downstream."}
    assert saved["metadata"]["cut_snap"][1]["moves"]
    once = srt.read_text(encoding="utf-8")

    second = CutSnap().execute({"edit_decisions_path": str(path)})  # already on pauses: nothing moves
    assert second.success, second.error
    assert srt.read_text(encoding="utf-8") == once


def _tone(segments, total, hop=0.01):
    """dB track: speech at -15 inside segments, -60 elsewhere."""
    return [-15.0 if any(a <= i * hop < b for a, b in segments) else -60.0 for i in range(int(total / hop))]


def test_snap_does_not_drop_a_kept_word():
    """Real case: out 18.00 after "De tudo." moved back to the gap before "De" (17.66)."""
    from tools.video.cut_snap import snap_point, word_reach
    words = [{"word": "verde.", "start": 1.04, "end": 1.36}, {"word": "De", "start": 1.7, "end": 1.85},
             {"word": "tudo.", "start": 1.85, "end": 2.0}, {"word": "Então", "start": 2.6, "end": 3.0}]
    lv = _tone([(0.2, 1.55), (1.7, 2.1), (2.6, 3.4)], 3.6)
    kw = dict(window=0.6, min_pause=0.1, pad=0.0)
    r = snap_point(lv, 0.0, 0.01, 1.8 + 0.05, "out", reach=word_reach(words, 2.0, "out"), **kw)
    assert r["confidence"] == "pause" and 1.85 <= r["to"] <= 2.75


def test_no_pause_without_losing_a_word_stays_put_and_is_flagged():
    from tools.video.cut_snap import snap_point
    lv = _tone([(0.2, 1.2), (1.5, 3.4)], 3.6)
    r = snap_point(lv, 0.0, 0.01, 1.7, "out", window=0.6, min_pause=0.1, pad=0.0, reach=(1.6, 1.8))
    assert r["confidence"] == "weak" and r["to"] == 1.7


def test_word_reach_sides():
    from tools.video.cut_snap import word_reach
    words = [{"start": 1.0, "end": 1.5}, {"start": 2.0, "end": 2.5}]
    lo, hi = word_reach(words, 1.7, "out", tol=0.1)
    assert (round(lo, 2), round(hi, 2)) == (1.4, 2.1)


def test_close_gaps_only_joins_tiny_skips_of_one_source():
    from tools.video.cut_snap import close_gaps
    cuts = [{"id": "a", "source": "x", "in_seconds": 1.0, "out_seconds": 7.98},
            {"id": "b", "source": "x", "in_seconds": 8.12, "out_seconds": 10.0},
            {"id": "c", "source": "x", "in_seconds": 13.0, "out_seconds": 15.0},
            {"id": "d", "source": "y", "in_seconds": 15.1, "out_seconds": 16.0}]
    closed = close_gaps(cuts, 0.25)
    assert [c["cut"] for c in closed] == ["a"] and cuts[0]["out_seconds"] == 8.12
    assert cuts[1]["out_seconds"] == 10.0 and cuts[2]["out_seconds"] == 15.0
    assert close_gaps(cuts, 0.0) == []


def test_short_word_at_the_start_is_not_clipped():
    """Real case: in 8.76 moved to 8.87 and the 0.16 s word "Vou" was lost."""
    from tools.video.cut_snap import snap_point, word_reach
    words = [{"word": "Enfim.", "start": 0.40, "end": 0.72}, {"word": "Vou", "start": 0.76, "end": 0.92},
             {"word": "ter", "start": 0.92, "end": 1.12}]
    reach = word_reach(words, 0.76, "in")
    lv = _tone([(0.0, 0.82), (0.93, 1.6)], 1.7)
    r = snap_point(lv, 0.0, 0.01, 0.76, "in", window=0.6, min_pause=0.1, pad=0.06, reach=reach)
    assert r["to"] <= 0.76 + 0.4 * 0.16 + 1e-6
