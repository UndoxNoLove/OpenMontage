"""Snap cut points to real pauses in the audio.

Cut points chosen from a transcript are only as precise as the transcript's
timestamps. Sentence-level timestamps are routinely off by a few tenths of a
second, which is enough to start a clip on the tail of the previous word
("...ah") or to end it before the last syllable. This tool measures the audio
around every ``in_seconds`` / ``out_seconds`` in ``edit_decisions`` and moves
each one to the nearest pause, then shifts the burned subtitle file so the
cues stay on the words.

It is deterministic and needs only FFmpeg, so a pipeline can run it between
``edit`` and ``compose`` regardless of which agent wrote the edit.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ResumeSupport,
    RetryPolicy,
    ToolResult,
    ToolStability,
    ToolTier,
)

HOP = 0.01  # seconds per loudness frame
_FLOOR_DB = -100.0


@dataclass
class Pause:
    start: float
    end: float


def smooth(levels: list[float], width: int = 5) -> list[float]:
    """Centered moving average in dB; ``width`` frames."""
    half = width // 2
    out = []
    for i in range(len(levels)):
        win = levels[max(0, i - half): i + half + 1]
        out.append(sum(win) / len(win))
    return out


MIN_CONTRAST_DB = 12.0  # speech must stand this far above the floor to trust a pause


def contrast(levels: list[float]) -> float:
    ranked = sorted(levels)
    return ranked[int(0.90 * (len(ranked) - 1))] - ranked[int(0.05 * (len(ranked) - 1))]


def quiet_threshold(levels: list[float]) -> float:
    """A level between the window's floor and its speech, from the window itself.

    Recordings differ by 20 dB or more in room noise and gain, so a fixed
    threshold either finds no pauses or finds pauses inside words.
    """
    ranked = sorted(levels)
    floor = ranked[int(0.05 * (len(ranked) - 1))]
    speech = ranked[int(0.90 * (len(ranked) - 1))]
    return min(floor + 0.35 * (speech - floor), speech - 10.0)


def find_pauses(levels: list[float], t0: float, hop: float, threshold: float,
                min_pause: float) -> list[Pause]:
    pauses, start = [], None
    for i, db in enumerate(levels + [float("inf")]):
        if db < threshold and start is None:
            start = i
        elif db >= threshold and start is not None:
            if (i - start) * hop >= min_pause:
                pauses.append(Pause(t0 + start * hop, t0 + i * hop))
            start = None
    return pauses


def snap_point(levels: list[float], t0: float, hop: float, target: float, kind: str,
               *, window: float, min_pause: float, pad: float,
               min_phrase: float = 0.45, reach: tuple[float, float] | None = None) -> dict[str, Any]:
    """Move ``target`` to the nearest pause edge.

    An in-point goes to the end of a pause (just before speech starts); an
    out-point goes to the start of a pause (just after speech stops). ``pad``
    keeps a little room so plosives and breaths are not clipped. When no pause
    exists within ``window`` (fast speech running into the next phrase), the
    point moves to the quietest moment in reach and is flagged as weak.

    A clip should not open on a stray filler ("ah", a breath) that sits alone
    between two pauses, nor close on one: an in-point whose following speech,
    or an out-point whose preceding speech, is shorter than ``min_phrase`` is
    passed over when another pause is in reach.

    ``reach`` (from ``word_reach``) bounds where the point may land, so a snap never
    drops a word the edit kept nor lets in one it left out. With no pause inside it
    the point stays where the edit put it, flagged as weak.
    """
    sm = smooth(levels)
    thr = quiet_threshold(sm)
    if contrast(sm) < MIN_CONTRAST_DB:
        # Noise (music, crowd, wind) as loud as the voice: a pause cannot be told
        # apart from a word, so guessing would move a correct point. Flag it.
        return {"kind": kind, "from": target, "to": target, "confidence": "noisy",
                "contrast_db": round(contrast(sm), 1)}
    every = find_pauses(sm, t0, hop, thr, min_pause)

    def speech_beside(j: int) -> float:
        if kind == "in":
            nxt = every[j + 1].start if j + 1 < len(every) else None
            return float("inf") if nxt is None else nxt - every[j].end
        prv = every[j - 1].end if j > 0 else None
        return float("inf") if prv is None else every[j].start - prv

    near = [j for j, p in enumerate(every)
            if p.end >= target - window and p.start <= target + window]
    full = [j for j in near if speech_beside(j) >= min_phrase]
    pauses = [every[j] for j in (full or near)]
    if pauses:
        if kind == "in":
            edge = lambda p: max(p.start, p.end - pad)
        else:
            edge = lambda p: min(p.end, p.start + pad)
        def placed(p: Pause) -> float:
            # Stay within reach; a pause that only touches the window is still
            # usable, with the point clamped inside it.
            lo, hi = max(p.start, target - window), min(p.end, target + window)
            if reach is not None and max(lo, reach[0]) <= min(hi, reach[1]):
                lo, hi = max(lo, reach[0]), min(hi, reach[1])
            return min(max(edge(p), lo), hi)

        if reach is not None:
            pauses = [p for p in (pauses + [every[j] for j in near if every[j] not in pauses])
                      if reach[0] <= placed(p) <= reach[1]]
            if not pauses:
                return {"kind": kind, "from": target, "to": target, "confidence": "weak",
                        "reason": "every pause in reach would drop or add a word",
                        "reach": [round(reach[0], 3), round(reach[1], 3)], "threshold_db": round(thr, 1)}
        best = min(pauses, key=lambda p: abs(placed(p) - target))
        new = placed(best)
        return {"kind": kind, "from": target, "to": round(new, 3), "confidence": "pause",
                    "pause": [round(best.start, 3), round(best.end, 3)], "threshold_db": round(thr, 1)}
    first, last = target - window, target + window
    if reach is not None:
        first, last = max(first, reach[0]), min(last, reach[1])
    lo = max(0, int(round((first - t0) / hop)))
    hi = min(len(sm), int(round((last - t0) / hop)) + 1)
    if lo >= hi:
        return {"kind": kind, "from": target, "to": target, "confidence": "unchanged",
                "threshold_db": round(thr, 1)}
    i = min(range(lo, hi), key=lambda k: (sm[k], abs(t0 + k * hop - target)))
    return {"kind": kind, "from": target, "to": round(t0 + i * hop, 3), "confidence": "weak",
            "level_db": round(sm[i], 1), "threshold_db": round(thr, 1)}


def word_reach(words: list[dict], target: float, kind: str, tol: float = 0.15) -> tuple[float, float]:
    """Where a cut point may land without changing which words the cut keeps.

    A word belongs to the side of ``target`` its midpoint is on. The point may enter
    a neighbouring word by ``tol``, the usual error of word timestamps, but never by
    more than 40% of that word: a short "I'll" lasts about as long as ``tol``.
    """
    def slack(w: dict) -> float:
        return min(tol, 0.4 * max(w["end"] - w["start"], 0.0))

    before = [w for w in words if (w["start"] + w["end"]) / 2 <= target]
    after = [w for w in words if (w["start"] + w["end"]) / 2 > target]
    lo = max(w["end"] - slack(w) for w in before) if before else float("-inf")
    hi = min(w["start"] + slack(w) for w in after) if after else float("inf")
    # Words kept by the cut are protected; overlapping timestamps must not empty the range.
    return (min(lo, target), max(hi, target))


def close_gaps(cuts: list[dict], gap: float) -> list[dict[str, Any]]:
    """Make consecutive cuts of one source continuous when they skip less than ``gap`` seconds.

    Removing a tenth of a second only adds a visible jump. The earlier cut is extended to
    where the next one starts, so the number of cuts and their order do not change.
    """
    closed = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        skip = float(b["in_seconds"]) - float(a["out_seconds"])
        same = a.get("source") == b.get("source") and (a.get("speed") or 1.0) == (b.get("speed") or 1.0)
        if (same and a.get("layer", "primary") == b.get("layer", "primary") == "primary"
                and skip != 0 and abs(skip) < gap and float(b["in_seconds"]) > float(a["in_seconds"])):
            closed.append({"index": i, "cut": a.get("id"), "closed_gap": round(skip, 3), "at": b["in_seconds"]})
            a["out_seconds"] = b["in_seconds"]
    return closed


# --- subtitles -------------------------------------------------------------

_CUE = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3}) --> (\d+):(\d\d):(\d\d)[,.](\d{3})")


def _ts(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _fmt(t: float) -> str:
    ms = int(round(max(t, 0.0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def _timeline(cuts: list[dict]) -> list[tuple[float, float, float, float]]:
    """(output_start, source_in, source_out, speed) for each cut in order."""
    out, t = [], 0.0
    for c in cuts:
        speed = float(c.get("speed") or 1.0)
        out.append((t, float(c["in_seconds"]), float(c["out_seconds"]), speed))
        t += (float(c["out_seconds"]) - float(c["in_seconds"])) / speed
    return out


def remap_srt(text: str, old_cuts: list[dict], new_cuts: list[dict]) -> str:
    """Move every cue so it stays on the same source moment after the cuts change.

    Cues are timed on the output timeline. Each one is mapped back to the source
    through the old cuts and forward through the new ones. A cue that no longer
    falls inside any cut is dropped; one that straddles a new edge is clamped.
    """
    old_tl, new_tl = _timeline(old_cuts), _timeline(new_cuts)

    def to_source(t: float) -> tuple[int, float] | None:
        for k, (o, a, b, sp) in enumerate(old_tl):
            if o - 1e-6 <= t <= o + (b - a) / sp + 1e-6:
                return k, a + (t - o) * sp
        return None

    def to_output(k: int, s: float) -> float:
        o, a, b, sp = new_tl[k]
        return o + (min(max(s, a), b) - a) / sp

    blocks, kept = re.split(r"\n\s*\n", text.strip()), []
    for block in blocks:
        lines = block.splitlines()
        idx = next((i for i, l in enumerate(lines) if _CUE.search(l)), None)
        if idx is None:
            continue
        m = _CUE.search(lines[idx])
        a, b = _ts(*m.groups()[:4]), _ts(*m.groups()[4:])
        sa, sb = to_source(a), to_source(b)
        if sa is None or sb is None:
            continue
        k = sa[0]
        na, nb = new_tl[k][1], new_tl[k][2]
        if sb[1] <= na or sa[1] >= nb:
            continue
        lines[idx] = f"{_fmt(to_output(k, sa[1]))} --> {_fmt(to_output(k, sb[1] if sb[0] == k else nb))}"
        kept.append(lines[idx:])
    return "\n\n".join(f"{n}\n" + "\n".join(b) for n, b in enumerate(kept, 1)) + "\n"


# --- tool ------------------------------------------------------------------

def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class CutSnap(BaseTool):
    name = "cut_snap"
    version = "0.2.0"
    tier = ToolTier.CORE
    capability = "video_post"
    provider = "ffmpeg"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg"]
    install_instructions = "Install FFmpeg: https://ffmpeg.org/download.html"
    agent_skills = ["ffmpeg"]
    capabilities = ["cut_point_snapping", "subtitle_retiming"]

    input_schema = {
        "type": "object",
        "required": ["edit_decisions_path"],
        "properties": {
            "edit_decisions_path": {"type": "string"},
            "project_dir": {
                "type": "string",
                "description": "Base for relative paths in edit_decisions (subtitles.source). "
                               "Defaults to the parent of the artifacts folder.",
            },
            "search_window": {"type": "number", "default": 0.6, "minimum": 0.05, "maximum": 2.0,
                              "description": "Farthest a cut point may move, in seconds."},
            "min_pause": {"type": "number", "default": 0.1, "minimum": 0.02,
                          "description": "Shortest quiet stretch that counts as a pause, in seconds."},
            "pad": {"type": "number", "default": 0.06, "minimum": 0.0,
                    "description": "Room kept between a cut and the nearest speech, in seconds."},
            "words_path": {"type": "string",
                           "description": "JSON with word timestamps in source seconds ({words: [{word, start, end}]}). "
                                          "When given, a snap never drops a word the edit kept nor adds one it left out. "
                                          "Only for edits whose cuts all come from that one source."},
            "close_gap": {"type": "number", "default": 0.0, "minimum": 0.0,
                          "description": "Join consecutive cuts of one source that skip less than this, in seconds."},
            "dry_run": {"type": "boolean", "default": False,
                        "description": "Report the moves without writing anything."},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=1,
                                       network_required=False)
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["FFmpeg error"])
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["edit_decisions_path", "search_window", "min_pause", "pad", "words_path",
                              "close_gap", "dry_run"]
    side_effects = [
        "rewrites edit_decisions cut points (backup kept as *.pre-snap.json)",
        "rewrites the subtitle file named in edit_decisions.subtitles.source (backup *.pre-snap)",
    ]
    user_visible_verification = [
        "Any move in needs_review (weak/noisy) was not confirmed by a clear pause: check it by ear",
        "Listen to the first and last second: no stray syllable, no clipped word",
        "Subtitles still land on the spoken words",
    ]

    def levels(self, source: Path, start: float, duration: float) -> list[float]:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source),
            "-vn", "-af",
            # Voice band only: hum, rumble and hiss stop masking the pauses.
            "highpass=f=200,lowpass=f=3800,"
            "aresample=16000,aformat=channel_layouts=mono,asetnsamples=n=160:p=0,"
            "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
            "-f", "null", "-",
        ]
        out = self.run_command(cmd, timeout=120).stdout
        vals = re.findall(r"RMS_level=(\S+)", out)
        return [_FLOOR_DB if v in ("-inf", "nan") else max(float(v), _FLOOR_DB) for v in vals]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        ed_path = Path(inputs["edit_decisions_path"])
        if not ed_path.exists():
            return ToolResult(success=False, error=f"edit_decisions not found: {ed_path}")
        window = float(inputs.get("search_window", 0.6))
        min_pause = float(inputs.get("min_pause", 0.1))
        pad = float(inputs.get("pad", 0.06))
        project_dir = Path(inputs.get("project_dir") or ed_path.parent.parent)

        ed = json.loads(ed_path.read_text(encoding="utf-8"))
        old_cuts = [dict(c) for c in ed.get("cuts", [])]
        words = None
        if inputs.get("words_path"):
            raw = json.loads(Path(inputs["words_path"]).read_text(encoding="utf-8"))
            words = raw["words"] if isinstance(raw, dict) else raw
            if len({c.get("source") for c in old_cuts}) > 1:
                return ToolResult(success=False, error="words_path covers one source; this edit uses several")
        moves = []
        for index, cut in enumerate(ed.get("cuts", [])):
            source = Path(str(cut.get("source", "")))
            if not source.is_absolute():
                source = project_dir / source
            if cut.get("layer", "primary") != "primary" or not source.exists():
                moves.append({"cut": cut.get("id"), "skipped": "not a primary cut with a local source"})
                continue
            for kind, key in (("in", "in_seconds"), ("out", "out_seconds")):
                target = float(cut[key])
                t0 = max(0.0, target - window - 0.3)
                try:
                    lv = self.levels(source, t0, target + window + 0.3 - t0)
                except Exception as exc:  # noqa: BLE001 - surface FFmpeg failures as tool errors
                    return ToolResult(success=False, error=f"FFmpeg error measuring {source}: {exc}")
                if not lv:
                    return ToolResult(success=False, error=f"FFmpeg error: no audio measured in {source}")
                move = snap_point(lv, t0, HOP, target, kind, window=window,
                                  min_pause=min_pause, pad=pad,
                                  reach=word_reach(words, target, kind) if words else None)
                move["index"] = index
                move["cut"] = cut.get("id")
                moves.append(move)
                cut[key] = move["to"]
            if float(cut["out_seconds"]) - float(cut["in_seconds"]) < 0.2:
                return ToolResult(success=False, error=f"cut {cut.get('id')} collapsed after snapping")

        closed = close_gaps(ed.get("cuts", []), float(inputs.get("close_gap") or 0.0))
        # a point inside a closed gap is no longer a cut: nothing to review there
        inner = {("out", m["index"]) for m in closed} | {("in", m["index"] + 1) for m in closed}
        review = [m for m in moves if (m.get("kind"), m.get("index")) not in inner and m.get("confidence") in ("weak", "noisy", "unchanged")]
        changed = any(m.get("to") is not None and m["to"] != m["from"] for m in moves) or bool(closed)
        sub_note = None
        subs = ed.get("subtitles") or {}
        sub_path = None
        if subs.get("source"):
            sub_path = Path(subs["source"])
            if not sub_path.is_absolute():
                sub_path = project_dir / sub_path
            if sub_path.suffix.lower() != ".srt" or not sub_path.exists():
                sub_note = f"subtitles not retimed: {sub_path} is not an existing .srt"
                sub_path = None

        data = {"moves": moves, "closed_gaps": closed, "changed": changed, "needs_review": review, "subtitles": str(sub_path) if sub_path else sub_note}
        if inputs.get("dry_run") or not changed:
            return ToolResult(success=True, data=data, duration_seconds=round(time.time() - started, 2))

        # Build every output first, then write: a failure must never leave the subtitles
        # retimed against cut points that were not saved (a rerun would shift them twice).
        meta = ed.get("metadata")
        if not isinstance(meta, dict):
            meta = ed["metadata"] = {}
        history = meta.get("cut_snap")
        if not isinstance(history, list):
            # An agent may have left a plain note here (e.g. "apply cut_snap downstream"); keep it.
            history = [] if history in (None, "") else [{"note": history}]
        history.append({"tool": f"{self.name}@{self.version}", "moves": [m for m in moves if "to" in m],
                        "closed_gaps": closed})
        meta["cut_snap"] = history
        new_ed = json.dumps(ed, ensure_ascii=False, indent=2)
        new_sub = old_sub = None
        if sub_path:
            old_sub = sub_path.read_text(encoding="utf-8")
            new_sub = remap_srt(old_sub, old_cuts, ed["cuts"])

        shutil.copyfile(ed_path, ed_path.with_suffix(".pre-snap.json"))
        artifacts = [str(ed_path)]
        if sub_path:
            sub_path.with_name(sub_path.name + ".pre-snap").write_text(old_sub, encoding="utf-8")
        _write_atomic(ed_path, new_ed)
        if sub_path:
            _write_atomic(sub_path, new_sub)
            artifacts.append(str(sub_path))
        return ToolResult(success=True, data=data, artifacts=artifacts,
                          duration_seconds=round(time.time() - started, 2))


if __name__ == "__main__":  # python -m tools.video.cut_snap <edit_decisions.json> [--words=w.json] [--close-gap=0.25] [--dry-run]
    import sys

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    request: dict[str, Any] = {"edit_decisions_path": args[0], "dry_run": "--dry-run" in sys.argv}
    if opts.get("words"):
        request["words_path"] = opts["words"]
    if opts.get("close-gap"):
        request["close_gap"] = float(opts["close-gap"])
    result = CutSnap().execute(request)
    print(json.dumps(result.data if result.success else {"error": result.error}, ensure_ascii=False, indent=2))
    sys.exit(0 if result.success else 1)
