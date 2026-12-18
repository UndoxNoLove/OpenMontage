"""Tighten long silent pauses inside the cuts of an edit.

``silence_cutter`` removes silence from a rendered file with one fixed dB level.
This tool works on the timeline instead: it splits the cuts in ``edit_decisions``
around each long pause, so nothing is encoded twice and captions, framing and
the manifest keep following the same edit.

A stretch is removed only when it is quiet *and* no transcribed word falls in it.
The quiet level comes from the recording itself (see ``cut_snap``). Loud stretches
without speech (music, an engine, a laugh) are content and stay; when the whole
cut is too noisy to tell a pause from a word, it is left alone and reported.
"""

from __future__ import annotations

import json
import shutil
import time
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
from tools.video.cut_snap import (
    HOP,
    MIN_CONTRAST_DB,
    CutSnap,
    _write_atomic,
    contrast,
    find_pauses,
    quiet_threshold,
    smooth,
)

Span = tuple[float, float]


def free_of_words(span: Span, words: list[dict], guard: float = 0.05) -> list[Span]:
    """The parts of ``span`` that no word (plus ``guard`` seconds around it) touches."""
    parts = [span]
    for w in words:
        a, b = w["start"] - guard, w["end"] + guard
        parts = [p for s, e in parts for p in ((s, min(e, a)), (max(s, b), e)) if p[1] - p[0] > 1e-6]
    return sorted(set(parts))


def long_pauses(levels: list[float], t0: float, words: list[dict], max_pause: float) -> list[Span]:
    sm = smooth(levels)
    quiet = find_pauses(sm, t0, HOP, quiet_threshold(sm), max_pause)
    return [s for p in quiet for s in free_of_words((p.start, p.end), words) if s[1] - s[0] >= max_pause]


def split_cut(cut: dict, pauses: list[Span], keep: float, min_piece: float = 0.4) -> tuple[list[dict], float]:
    """Split one cut around its pauses, leaving ``keep`` seconds of each; returns (pieces, removed)."""
    a, b = float(cut["in_seconds"]), float(cut["out_seconds"])
    edges, t = [], a
    for s, e in pauses:
        # at the head or tail of a cut there is no speech on the outer side: keep only the inner half
        lo = a if s <= a + 0.02 else s + keep / 2
        hi = b if e >= b - 0.02 else e - keep / 2
        if hi - lo < 0.1:
            continue
        if lo > t:
            if lo - t < min_piece:
                continue    # a sliver between two removals would only flash on screen
            edges.append((t, lo))
        t = hi
    if b > t:
        edges.append((t, b))
    if not edges:
        return [cut], 0.0
    if len(edges) == 1:
        pieces = [dict(cut, in_seconds=round(edges[0][0], 3), out_seconds=round(edges[0][1], 3))]
    else:
        pieces = [dict(cut, id=f"{cut.get('id', 'cut')}-{n}", in_seconds=round(s, 3), out_seconds=round(e, 3))
                  for n, (s, e) in enumerate(edges, 1)]
    return pieces, round((b - a) - sum(e - s for s, e in edges), 3)


class PauseTrim(BaseTool):
    name = "pause_trim"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "video_post"
    provider = "ffmpeg"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg"]
    install_instructions = "Install FFmpeg: https://ffmpeg.org/download.html"
    agent_skills = ["ffmpeg"]
    capabilities = ["silence_removal", "timeline_tightening"]

    input_schema = {
        "type": "object",
        "required": ["edit_decisions_path", "words_path"],
        "properties": {
            "edit_decisions_path": {"type": "string"},
            "words_path": {"type": "string",
                           "description": "JSON with word timestamps in source seconds ({words: [{word, start, end}]})."},
            "project_dir": {"type": "string"},
            "max_pause": {"type": "number", "default": 0.6, "minimum": 0.2,
                          "description": "Silent stretches at least this long are tightened, in seconds."},
            "keep": {"type": "number", "default": 0.25, "minimum": 0.0,
                     "description": "Silence left in place of each one, in seconds."},
            "dry_run": {"type": "boolean", "default": False},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=1, network_required=False)
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["FFmpeg error"])
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["edit_decisions_path", "words_path", "max_pause", "keep", "dry_run"]
    side_effects = ["rewrites edit_decisions cuts (backup kept as *.pre-pause.json)"]
    user_visible_verification = [
        "Listen across each new cut: the rhythm is tighter and no word is clipped",
        "Rebuild captions from the words: an existing subtitle file is not retimed",
    ]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        ed_path, words_path = Path(inputs["edit_decisions_path"]), Path(inputs["words_path"])
        for p in (ed_path, words_path):
            if not p.exists():
                return ToolResult(success=False, error=f"not found: {p}")
        max_pause, keep = float(inputs.get("max_pause", 0.6)), float(inputs.get("keep", 0.25))
        if keep >= max_pause:
            return ToolResult(success=False, error="keep must be shorter than max_pause")
        project_dir = Path(inputs.get("project_dir") or ed_path.parent.parent)
        ed = json.loads(ed_path.read_text(encoding="utf-8"))
        raw = json.loads(words_path.read_text(encoding="utf-8"))
        words = raw["words"] if isinstance(raw, dict) else raw
        if len({c.get("source") for c in ed.get("cuts", [])}) > 1:
            return ToolResult(success=False, error="words_path covers one source; this edit uses several")

        new_cuts, removed, skipped = [], [], []
        for cut in ed.get("cuts", []):
            source = Path(str(cut.get("source", "")))
            source = source if source.is_absolute() else project_dir / source
            if cut.get("layer", "primary") != "primary" or not source.exists():
                skipped.append({"cut": cut.get("id"), "reason": "not a primary cut with a local source"})
                new_cuts.append(cut)
                continue
            a, b = float(cut["in_seconds"]), float(cut["out_seconds"])
            try:
                levels = CutSnap().levels(source, a, b - a)
            except Exception as exc:  # noqa: BLE001 - surface FFmpeg failures as tool errors
                return ToolResult(success=False, error=f"FFmpeg error measuring {source}: {exc}")
            if not levels or contrast(smooth(levels)) < MIN_CONTRAST_DB:
                skipped.append({"cut": cut.get("id"), "reason": "too noisy to tell a pause from a word"})
                new_cuts.append(cut)
                continue
            pauses = long_pauses(levels, a, words, max_pause)
            pieces, gone = split_cut(cut, pauses, keep)
            if gone:
                removed.append({"cut": cut.get("id"), "pauses": [[round(s, 2), round(e, 2)] for s, e in pauses],
                                "removed_seconds": gone})
            new_cuts.extend(pieces)

        total = round(sum(r["removed_seconds"] for r in removed), 3)
        data = {"removed": removed, "removed_seconds": total, "skipped": skipped, "cuts": len(new_cuts),
                "applied": bool(total) and not inputs.get("dry_run")}
        if not data["applied"]:
            return ToolResult(success=True, data=data, duration_seconds=round(time.time() - started, 2))
        ed["cuts"] = new_cuts
        meta = ed.get("metadata")
        if not isinstance(meta, dict):
            meta = ed["metadata"] = {}
        meta["pause_trim"] = {"tool": f"{self.name}@{self.version}", "removed": removed, "removed_seconds": total}
        text = json.dumps(ed, ensure_ascii=False, indent=2)
        shutil.copyfile(ed_path, ed_path.with_suffix(".pre-pause.json"))
        _write_atomic(ed_path, text)
        return ToolResult(success=True, data=data, artifacts=[str(ed_path)],
                          duration_seconds=round(time.time() - started, 2))


if __name__ == "__main__":  # python -m tools.video.pause_trim '<json inputs>'
    import sys

    result = PauseTrim().execute(json.loads(sys.argv[1]))
    print(json.dumps(result.data if result.success else {"error": result.error}, ensure_ascii=False))
    sys.exit(0 if result.success else 1)
