"""insert_detect: inserted graphics (ads, promo cards) found from pixels, removed from the edit."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.video.insert_detect import (
    InsertDetect,
    find_inserts,
    remap_srt_by_source,
    subtract,
    window_is_graphic,
)


# --- the window rule, on the values measured on a real vlog with an ad (18/12) ----------------------

@pytest.mark.parametrize("ident,grain,bright,expected", [
    (0.97, 0.04, 4, True),     # logo card on black
    (1.00, 0.03, 227, True),   # URL card on white
    (0.80, 0.18, 213, True),   # product page scrolling (bright, frozen)
    (0.84, 0.12, 4, False),    # night footage, camera still
    (0.80, 0.17, 13, False),   # night footage
    (0.25, 0.48, 62, False),   # footage with movement
    (0.37, 0.20, 220, False),  # bright transition with movement
])
def test_window_rule_on_measured_values(ident, grain, bright, expected):
    assert window_is_graphic(ident, grain, bright) is expected


def _w(t0, n, graphic):
    return [{"t": t0 + 0.5 * i, "graphic": graphic} for i in range(n)]


def test_insert_is_a_graphic_shot_between_hard_cuts():
    windows = _w(0, 29, False) + _w(14.5, 12, True) + _w(20.5, 5, False) + _w(23.0, 13, False)
    ins = find_inserts([14.59, 22.46, 22.83], windows, 0.0, 29.7)
    assert len(ins) == 1
    assert ins[0]["start"] == 14.59 and ins[0]["end"] == 22.83  # short transition shot absorbed


def test_dark_footage_alone_is_not_an_insert():
    assert find_inserts([], _w(0, 20, False), 0.0, 10.0) == []


def test_short_graphic_flash_is_ignored():
    windows = _w(0, 10, False) + _w(5, 2, True) + _w(6, 8, False)
    assert find_inserts([5.0, 6.0], windows, 0.0, 10.0) == []


def test_subtract_splits_the_cut_around_the_insert():
    cut = {"id": "m", "source": "s.mp4", "in_seconds": 1.93, "out_seconds": 31.61}
    out = subtract([cut], [{"start": 16.52, "end": 24.76}])
    assert [(c["in_seconds"], c["out_seconds"]) for c in out] == [(1.93, 16.52), (24.76, 31.61)]
    assert [c["id"] for c in out] == ["m-1", "m-2"]


def test_srt_follows_source_time_across_the_removed_stretch():
    old = [{"in_seconds": 10.0, "out_seconds": 20.0}]
    new = [{"in_seconds": 10.0, "out_seconds": 13.0}, {"in_seconds": 17.0, "out_seconds": 20.0}]
    srt = ("1\n00:00:01,000 --> 00:00:02,000\nantes\n\n"
           "2\n00:00:04,000 --> 00:00:05,000\nno anúncio\n\n"
           "3\n00:00:07,500 --> 00:00:08,500\ndepois\n")
    out = remap_srt_by_source(srt, old, new)
    assert "no anúncio" not in out
    assert "00:00:01,000 --> 00:00:02,000\nantes" in out
    assert "00:00:03,500 --> 00:00:04,500\ndepois" in out   # 17.5 s source -> 3 + 0.5


# --- real pixels ------------------------------------------------------------------------------------

def _make(tmp: Path) -> Path:
    def seg(name, src, d):
        p = tmp / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{src}{':' if '=' in src else '='}s=640x360:r=25:d={d}",
                        "-vf", "format=yuv420p" if "noise" not in name else "noise=alls=24:allf=t,format=yuv420p",
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(p)], check=True)
        return p
    parts = [seg("noise_footage", "testsrc2", 3), seg("card", "color=c=black", 2.5),
             seg("page", "color=c=0xF0F0F0", 2), seg("noise_dark", "color=c=0x101010", 3)]
    lst = tmp / "l.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
    out = tmp / "vlog.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)],
                   check=True)
    return out


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_detects_card_and_page_but_not_dark_footage(tmp_path: Path):
    pytest.importorskip("cv2")
    v = _make(tmp_path)
    r = InsertDetect().execute({"operation": "detect", "video_path": str(v), "start_seconds": 0, "end_seconds": 10.5})
    assert r.success, r.error
    ins = r.data["inserts"]
    assert len(ins) == 1, (ins, r.data["hard_cuts"])
    assert abs(ins[0]["start"] - 3.0) < 0.15 and abs(ins[0]["end"] - 7.5) < 0.15


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_apply_rewrites_cuts_and_subtitles_with_backups(tmp_path: Path):
    pytest.importorskip("cv2")
    v = _make(tmp_path)
    proj = tmp_path / "p"
    (proj / "artifacts").mkdir(parents=True)
    (proj / "s.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nantes\n\n"
                                "2\n00:00:04,000 --> 00:00:05,000\nno anúncio\n\n"
                                "3\n00:00:08,000 --> 00:00:09,000\ndepois\n", encoding="utf-8")
    ed = {"version": "1.0", "cuts": [{"id": "a", "source": str(v), "in_seconds": 0.0, "out_seconds": 10.5}],
          "subtitles": {"enabled": True, "source": "s.srt"}, "metadata": {"insert_detect": "note"}}
    path = proj / "artifacts" / "edit_decisions.json"
    path.write_text(json.dumps(ed), encoding="utf-8")
    r = InsertDetect().execute({"operation": "apply", "edit_decisions_path": str(path)})
    assert r.success, r.error
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["cuts"]) == 2
    assert saved["metadata"]["insert_detect"][-1]["removed"]
    srt = (proj / "s.srt").read_text(encoding="utf-8")
    assert "no anúncio" not in srt and "antes" in srt and "depois" in srt
    assert path.with_suffix(".pre-insert.json").exists() and (proj / "s.srt.pre-insert").exists()
