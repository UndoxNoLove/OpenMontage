"""Subtitle generation tool.

Converts word-level timestamps from the transcriber into SRT, VTT,
or caption JSON formats. Pure Python — no external dependencies beyond
the standard library.
"""

from __future__ import annotations

import json
import math
import re
import time
from html import escape
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolStability,
    ToolTier,
)


class SubtitleGen(BaseTool):
    name = "subtitle_gen"
    version = "0.2.0"
    tier = ToolTier.CORE
    capability = "subtitle"
    provider = "openmontage"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = []  # pure Python
    install_instructions = "No external dependencies required."
    agent_skills = ["remotion-best-practices"]

    capabilities = ["generate_srt", "generate_vtt", "generate_caption_json"]

    input_schema = {
        "type": "object",
        "required": ["segments"],
        "properties": {
            "segments": {
                "type": "array",
                "description": "Transcript segments with word or sentence timestamps in seconds; accepts start/end and Doubao startTime/endTime.",
            },
            "format": {
                "type": "string",
                "enum": ["srt", "vtt", "json"],
                "default": "srt",
            },
            "output_path": {"type": "string"},
            "max_chars_per_line": {"type": "integer", "default": 42},
            "max_words_per_cue": {"type": "integer", "default": 8},
            "highlight_style": {
                "type": "string",
                "enum": ["none", "word_by_word", "karaoke"],
                "default": "none",
            },
            "break_on_sentence": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Never put the end of one sentence and the start of the next in one cue. "
                    "A word starts a sentence after . ? ! or …, or when it is capitalized and the "
                    "previous word is not (ASR capitalizes sentence starts) and is longer than 3 "
                    "letters (so 'as Ford' or 'Ford Yaro' stay together)."
                ),
            },
            "pause_break_seconds": {
                "type": "number",
                "description": "Start a new cue when the silence before a word is at least this long.",
            },
            "min_cue_seconds": {
                "type": "number",
                "description": (
                    "For very short cues (e.g. max_words_per_cue=1): a word gone before this long shares its cue "
                    "with the next one, and a cue stays up until the next when the gap is small, so nothing flashes."
                ),
            },
            "cuts": {
                "type": "array",
                "description": (
                    "Edit timeline, in source seconds: [{in_seconds, out_seconds, speed?}]. Word "
                    "timestamps are source time; they are mapped to output time, words outside every "
                    "cut are dropped, and no cue spans two cuts."
                ),
            },
            "corrections": {
                "type": "object",
                "description": (
                    "Dictionary of word corrections for common ASR misrecognitions. "
                    "Keys are the wrong word (case-insensitive), values are the "
                    "correct replacement. Applied before generating subtitles. "
                    "Example: {\"cloud\": \"Claude\", \"co-pilot\": \"Copilot\"}."
                ),
            },
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=128, vram_mb=0, disk_mb=10)
    idempotency_key_fields = [
        "segments", "format", "max_chars_per_line", "max_words_per_cue",
        "highlight_style", "corrections", "break_on_sentence", "pause_break_seconds", "cuts", "min_cue_seconds",
    ]
    side_effects = ["writes subtitle file to output_path"]
    user_visible_verification = [
        "Play video with generated subtitles and verify timing",
    ]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        try:
            segments = self._normalize_timestamps(inputs["segments"])
        except ValueError as exc:
            return ToolResult(success=False, error=str(exc))
        fmt = inputs.get("format", "srt")
        max_words = inputs.get("max_words_per_cue", 8)
        max_chars = inputs.get("max_chars_per_line", 42)
        highlight_style = inputs.get("highlight_style", "none")
        output_path = inputs.get("output_path")
        corrections = inputs.get("corrections")

        start = time.time()

        # Apply word corrections if provided
        if corrections:
            segments = self._apply_corrections(segments, corrections)

        breaks = {
            "sentence": bool(inputs.get("break_on_sentence", False)),
            "pause": inputs.get("pause_break_seconds"),
        }
        dropped = 0
        if breaks["sentence"] or breaks["pause"] is not None or inputs.get("cuts"):
            segments = self._glue_tokens(segments)
        if inputs.get("cuts"):
            segments, dropped = self._apply_cuts(segments, inputs["cuts"])
            breaks["per_segment"] = True

        # Build cues from word-level timestamps
        min_cue = float(inputs.get("min_cue_seconds") or 0)
        breaks["min_cue"] = min_cue
        cues = self._build_cues(segments, max_words, max_chars, breaks)
        if min_cue:
            self._hold_cues(cues, min_cue)

        if fmt == "srt":
            content = self._render_srt(cues, highlight_style)
            ext = ".srt"
        elif fmt == "vtt":
            content = self._render_vtt(cues, highlight_style)
            ext = ".vtt"
        elif fmt == "json":
            content = json.dumps({"cues": cues, "highlight_style": highlight_style}, indent=2)
            ext = ".caption.json"
        else:
            return ToolResult(success=False, error=f"Unknown format: {fmt}")

        if output_path is None:
            output_path = f"subtitles{ext}"
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")

        elapsed = time.time() - start

        return ToolResult(
            success=True,
            data={
                "format": fmt,
                "cue_count": len(cues),
                "output": str(out),
                "words_dropped_outside_cuts": dropped,
            },
            artifacts=[str(out)],
            duration_seconds=round(elapsed, 2),
        )

    @staticmethod
    def _normalize_timestamps(segments: list[dict]) -> list[dict]:
        """Accept canonical and Doubao timestamps, both in seconds, without mutation."""
        def normalize(item: dict, location: str) -> dict:
            result = dict(item)
            # Prefer a complete canonical pair; never guess missing timing.
            if "start" in item and "end" in item:
                start, end = item["start"], item["end"]
            elif "startTime" in item and "endTime" in item:
                start, end = item["startTime"], item["endTime"]
            else:
                raise ValueError(f"Missing timestamps at {location}: expected start/end or startTime/endTime")
            if any(isinstance(t, bool) or not isinstance(t, (int, float))
                   or not math.isfinite(t) for t in (start, end)):
                raise ValueError(f"Invalid timestamps at {location}: expected finite numbers in seconds")
            if start < 0 or end < start:
                raise ValueError(f"Invalid timestamp range at {location}: expected 0 <= start <= end")
            result.update(start=start, end=end)
            return result

        normalized = []
        for index, segment in enumerate(segments):
            words = segment.get("words", [])
            if words:
                result = dict(segment)
                result["words"] = [normalize(word, f"segments[{index}].words[{wi}]")
                                   for wi, word in enumerate(words)]
            elif "text" in segment:
                result = normalize(segment, f"segments[{index}]")
            else:
                result = dict(segment)
            normalized.append(result)
        return normalized

    @staticmethod
    def _join_tokens(tokens: list[str], rendered: list[str] | None = None) -> str:
        """Join Chinese tokens without spaces while retaining Latin word spacing.

        Optional rendered tokens allow karaoke markup without changing spacing.
        """
        def chinese_boundary(char: str) -> bool:
            return ("\u3400" <= char <= "\u9fff" or "\U00020000" <= char <= "\U000323af"
                    or char in "，。！？；：、（）【】《》")

        parts = []
        previous = ""
        for token, display in zip(tokens, rendered if rendered is not None else tokens):
            token = token.strip()
            if not token:
                continue
            # Standalone quotes attach inward. The outer spacing follows the adjacent text.
            if previous and not (
                chinese_boundary(previous[-1])
                or chinese_boundary(token[0])
                or previous in ("“", "‘")
                or token in ("”", "’")
            ):
                parts.append(" ")
            parts.append(display.strip())
            previous = token
        return "".join(parts)

    @staticmethod
    def _apply_corrections(
        segments: list[dict], corrections: dict[str, str]
    ) -> list[dict]:
        """Apply word-level corrections to transcript segments.

        Handles case-insensitive matching and preserves punctuation.
        """
        import copy

        corr = {k.lower(): v for k, v in corrections.items()}
        result = copy.deepcopy(segments)

        for seg in result:
            words = seg.get("words", [])
            for w in words:
                raw = w.get("word", "").strip()
                # Strip punctuation for lookup, preserve it
                stripped = raw.lower().rstrip(".,!?;:'\"")
                if stripped in corr:
                    trailing = raw[len(stripped):]
                    w["word"] = corr[stripped] + trailing
            # Also fix segment-level text
            if "text" in seg and words:
                seg["text"] = SubtitleGen._join_tokens([w["word"] for w in words])
            elif "text" in seg:
                for wrong, right in corr.items():
                    import re as _re
                    seg["text"] = _re.sub(
                        r"\b" + _re.escape(wrong) + r"\b",
                        lambda match, replacement=right: replacement,
                        seg["text"],
                        flags=_re.IGNORECASE,
                    )

        return result

    @staticmethod
    def _glue_tokens(segments: list[dict]) -> list[dict]:
        """Rejoin words the ASR tokenizer split at punctuation: "X" + "-Drive", "1" + ",80m".

        Left apart they render with a space inside the word and can land in different cues.
        """
        tail = re.compile(r"^(?:[-'’.,%][^\W_]|[,.;:!?%…]+$)")
        out = []
        for seg in segments:
            words: list[dict] = []
            for w in seg.get("words", []):
                token = w["word"].strip()
                if words and tail.match(token) and w["start"] - words[-1]["end"] < 0.3:
                    words[-1] = dict(words[-1], word=words[-1]["word"].rstrip() + token,
                                     end=max(words[-1]["end"], w["end"]))
                else:
                    words.append(w)
            out.append(dict(seg, words=words) if words else seg)
        return out

    @staticmethod
    def _apply_cuts(segments: list[dict], cuts: list[dict]) -> tuple[list[dict], int]:
        """Map source-time words onto the edit timeline; one segment per cut so no cue spans a cut."""
        words = [w for seg in segments for w in seg.get("words", [])]
        out, offset, kept = [], 0.0, 0
        for c in cuts:
            a, b = float(c["in_seconds"]), float(c["out_seconds"])
            sp = float(c.get("speed", 1.0) or 1.0)
            inside = []
            for w in words:
                # a word cut by an edge keeps its caption while part of it is still heard
                overlap = min(w["end"], b) - max(w["start"], a)
                # ASR sometimes gives a spoken word zero length: it still belongs to the cut it falls in
                instant = w["end"] == w["start"] and a <= w["start"] < b
                if instant or (overlap >= min(0.08, max(w["end"] - w["start"], 0.0) / 2) and overlap > 0):
                    inside.append(dict(
                        w,
                        start=round(offset + (max(w["start"], a) - a) / sp, 3),
                        end=round(offset + (min(w["end"], b) - a) / sp, 3),
                    ))
            kept += len(inside)
            out.append({"words": inside})
            offset += (b - a) / sp
        return out, len(words) - kept

    @staticmethod
    def _starts_sentence(prev: dict, word: dict, breaks: dict) -> bool:
        pause = breaks.get("pause")
        if pause is not None and word["start"] - prev["end"] >= float(pause):
            return True
        if not breaks.get("sentence"):
            return False
        p, w = prev["word"].strip(), word["word"].strip()
        if p.endswith((".", "?", "!", "…")):
            return True
        letters = [ch for ch in p if ch.isalpha()]
        return (w[:1].isupper() and not p[:1].isupper() and len(letters) > 3
                and not p.endswith((",", ";", ":")))

    def _build_cues(
        self, segments: list[dict], max_words: int, max_chars: int, breaks: dict | None = None
    ) -> list[dict]:
        """Group words into display cues respecting max_words and max_chars.

        With ``breaks`` a cue also closes at a sentence start or a long pause, and when
        segments come from ``cuts`` a cue never spans two segments.
        """
        breaks = breaks or {}
        if breaks.get("sentence") or breaks.get("pause") is not None or breaks.get("per_segment"):
            cues: list[dict] = []
            for seg in segments:
                for cue in self._build_cues_flat(seg.get("words", []) or (
                        [{"word": seg["text"], "start": seg["start"], "end": seg["end"]}]
                        if "text" in seg else []), max_words, max_chars, breaks):
                    cue["index"] = len(cues) + 1
                    cues.append(cue)
            return cues
        return self._build_cues_legacy(segments, max_words, max_chars)

    def _build_cues_flat(self, words: list[dict], max_words: int, max_chars: int,
                         breaks: dict) -> list[dict]:
        cues, buf = [], []

        def flush():
            if buf:
                cues.append({
                    "index": len(cues) + 1,
                    "start": buf[0]["start"],
                    "end": buf[-1]["end"],
                    "text": self._join_tokens([b["word"] for b in buf]),
                    "words": [{"word": b["word"].strip(), "start": b["start"], "end": b["end"]}
                              for b in buf],
                })

        for w in words:
            candidate = self._join_tokens([b["word"] for b in buf] + [w["word"].strip()])
            full = len(buf) >= max_words
            if full and breaks.get("min_cue") and len(buf) <= max_words:
                full = w["start"] - buf[0]["start"] >= breaks["min_cue"]
            if buf and (full or len(candidate) > max_chars
                        or self._starts_sentence(buf[-1], w, breaks)):
                flush()
                buf = []
            buf.append(w)
        flush()
        return cues

    @staticmethod
    def _hold_cues(cues: list[dict], min_cue: float, bridge: float = 0.3) -> None:
        """Keep each cue (and its last word) up until the next one when the gap is short, and never under min_cue."""
        for i, c in enumerate(cues):
            nxt = cues[i + 1]["start"] if i + 1 < len(cues) else None
            end = max(c["end"], c["start"] + min_cue)
            if nxt is not None and nxt - end < bridge:
                end = nxt
            if end != c["end"]:
                c["end"] = round(end, 3)
                if c.get("words"):
                    c["words"][-1]["end"] = c["end"]

    def _build_cues_legacy(
        self, segments: list[dict], max_words: int, max_chars: int
    ) -> list[dict]:
        """Group words into display cues respecting max_words and max_chars."""
        # Collect all words with timestamps
        all_words = []
        for seg in segments:
            words = seg.get("words", [])
            if words:
                all_words.extend(words)
            elif "text" in seg:
                # Fallback: segment-level only (no word timestamps)
                all_words.append({
                    "word": seg["text"],
                    "start": seg["start"],
                    "end": seg["end"],
                })

        if not all_words:
            return []

        cues = []
        buf: list[dict] = []
        buf_text = ""

        for w in all_words:
            word_text = w["word"].strip()
            candidate = self._join_tokens([b["word"] for b in buf] + [word_text])

            if buf and (len(buf) >= max_words or len(candidate) > max_chars):
                cues.append({
                    "index": len(cues) + 1,
                    "start": buf[0]["start"],
                    "end": buf[-1]["end"],
                    "text": buf_text,
                    "words": [
                        {"word": b["word"].strip(), "start": b["start"], "end": b["end"]}
                        for b in buf
                    ],
                })
                buf = []
                buf_text = ""

            buf.append(w)
            buf_text = self._join_tokens([b["word"] for b in buf])

        # Flush remaining
        if buf:
            cues.append({
                "index": len(cues) + 1,
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "text": buf_text,
                "words": [
                    {"word": b["word"].strip(), "start": b["start"], "end": b["end"]}
                    for b in buf
                ],
            })

        return cues

    def _render_srt(self, cues: list[dict], highlight_style: str = "none") -> str:
        lines = []
        if highlight_style == "word_by_word":
            # Emit one cue per word for word-by-word reveal
            idx = 1
            for cue in cues:
                for word_info in cue.get("words", []):
                    lines.append(str(idx))
                    lines.append(
                        f"{self._ts_srt(word_info['start'])} --> {self._ts_srt(word_info['end'])}"
                    )
                    lines.append(word_info["word"])
                    lines.append("")
                    idx += 1
        elif highlight_style == "karaoke":
            # Show full cue text but bold the active word using SRT HTML tags
            for cue in cues:
                words = cue.get("words", [])
                if not words:
                    lines.append(str(cue["index"]))
                    lines.append(f"{self._ts_srt(cue['start'])} --> {self._ts_srt(cue['end'])}")
                    lines.append(cue["text"])
                    lines.append("")
                    continue
                for wi, word_info in enumerate(words):
                    lines.append(str(cue["index"] * 100 + wi))
                    lines.append(
                        f"{self._ts_srt(word_info['start'])} --> {self._ts_srt(word_info['end'])}"
                    )
                    parts = []
                    for wj, w in enumerate(words):
                        if wj == wi:
                            parts.append(f"<b>{w['word']}</b>")
                        else:
                            parts.append(w["word"])
                    lines.append(self._join_tokens([w["word"] for w in words], parts))
                    lines.append("")
        else:
            for cue in cues:
                lines.append(str(cue["index"]))
                lines.append(f"{self._ts_srt(cue['start'])} --> {self._ts_srt(cue['end'])}")
                lines.append(cue["text"])
                lines.append("")
        return "\n".join(lines)

    def _render_vtt(self, cues: list[dict], highlight_style: str = "none") -> str:
        lines = ["WEBVTT", ""]
        if highlight_style == "word_by_word":
            for cue in cues:
                for word_info in cue.get("words", []):
                    lines.append(
                        f"{self._ts_vtt(word_info['start'])} --> {self._ts_vtt(word_info['end'])}"
                    )
                    lines.append(escape(word_info["word"], quote=False))
                    lines.append("")
        elif highlight_style == "karaoke":
            for cue in cues:
                words = cue.get("words", [])
                if not words:
                    lines.append(f"{self._ts_vtt(cue['start'])} --> {self._ts_vtt(cue['end'])}")
                    lines.append(escape(cue["text"], quote=False))
                    lines.append("")
                    continue
                for wi, word_info in enumerate(words):
                    lines.append(
                        f"{self._ts_vtt(word_info['start'])} --> {self._ts_vtt(word_info['end'])}"
                    )
                    parts = []
                    for wj, w in enumerate(words):
                        if wj == wi:
                            parts.append(f"<b>{escape(w['word'], quote=False)}</b>")
                        else:
                            parts.append(escape(w["word"], quote=False))
                    lines.append(self._join_tokens([w["word"] for w in words], parts))
                    lines.append("")
        else:
            for cue in cues:
                lines.append(f"{self._ts_vtt(cue['start'])} --> {self._ts_vtt(cue['end'])}")
                lines.append(escape(cue["text"], quote=False))
                lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _hmsms(seconds: float) -> tuple[int, int, int, int]:
        """Decompose seconds into (h, m, s, ms), rounding to whole ms first.

        Rounding to total milliseconds before splitting the fields lets the
        carry propagate: 0.9995s+ must become the next second (…,000), not a
        malformed 4-digit …,1000 with the seconds field left unincremented.
        """
        total_ms = int(round(max(0.0, seconds) * 1000))
        h, rem = divmod(total_ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, ms = divmod(rem, 1_000)
        return h, m, s, ms

    @classmethod
    def _ts_srt(cls, seconds: float) -> str:
        """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
        h, m, s, ms = cls._hmsms(seconds)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    @classmethod
    def _ts_vtt(cls, seconds: float) -> str:
        """Format seconds as VTT timestamp: HH:MM:SS.mmm"""
        h, m, s, ms = cls._hmsms(seconds)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
