"""pause_trim: long silent pauses leave the timeline, speech and loud moments stay."""

import json
import shutil
import subprocess

import pytest

from tools.video.pause_trim import PauseTrim, free_of_words, long_pauses, split_cut


def _track(loud, total, hop=0.01):
    return [-15.0 if any(a <= i * hop < b for a, b in loud) else -60.0 for i in range(int(total / hop))]


def test_free_of_words_respects_every_word():
    assert free_of_words((1.0, 3.0), [{"start": 1.8, "end": 2.0}], guard=0.0) == [(1.0, 1.8), (2.0, 3.0)]


def test_only_long_quiet_stretches_without_words():
    lv = _track([(0, 1), (2, 3), (3.3, 4)], 4.0)
    found = long_pauses(lv, 0.0, [], 0.6)
    assert len(found) == 1 and abs(found[0][0] - 1) < 0.1 and abs(found[0][1] - 2) < 0.1
    whispered = [{"start": 1.4, "end": 1.6}]
    assert long_pauses(lv, 0.0, whispered, 0.6) == []


def test_split_keeps_part_of_the_pause_and_order():
    pieces, gone = split_cut({"id": "c", "in_seconds": 0.0, "out_seconds": 4.0}, [(1.0, 2.0)], 0.2)
    assert [(p["in_seconds"], p["out_seconds"]) for p in pieces] == [(0.0, 1.1), (1.9, 4.0)]
    assert [p["id"] for p in pieces] == ["c-1", "c-2"] and gone == 0.8


def test_tail_pause_is_trimmed_without_a_new_piece():
    pieces, gone = split_cut({"id": "c", "in_seconds": 0.0, "out_seconds": 4.0}, [(3.0, 4.0)], 0.2)
    assert [(p["id"], p["in_seconds"], p["out_seconds"]) for p in pieces] == [("c", 0.0, 3.1)] and gone == 0.9


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_tool_on_real_audio(tmp_path):
    src = tmp_path / "s.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "aevalsrc='0.4*sin(2*PI*600*t)*(lt(t,2)+gt(t,3.5))':s=16000:d=6", str(src)], check=True)
    (tmp_path / "artifacts").mkdir()
    ed = tmp_path / "artifacts" / "edit_decisions.json"
    ed.write_text(json.dumps({"cuts": [{"id": "a", "source": str(src), "in_seconds": 0.0, "out_seconds": 6.0}]}))
    words = tmp_path / "w.json"
    words.write_text(json.dumps({"words": [{"word": "oi", "start": 0.0, "end": 1.9}]}))
    r = PauseTrim().execute({"edit_decisions_path": str(ed), "words_path": str(words)})
    assert r.success, r.error
    cuts = json.loads(ed.read_text())["cuts"]
    assert len(cuts) == 2 and 1.0 < r.data["removed_seconds"] < 1.4
    assert ed.with_suffix(".pre-pause.json").exists()
