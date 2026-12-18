"""Find inserted graphics (ads, promo cards, screen recordings) inside filmed footage — deterministically.

A vlog with a sponsor or merch ad cut into the middle: a logo card, a product page scrolling, a
URL card. Cutting a short from that vlog carries the ad along. This tool finds such inserts from
the pixels alone, so the edit can drop them without a model looking at every frame.

How (measured on real footage before being written down):

* The footage is split at hard cuts (large frame-to-frame change on a small thumbnail).
* Every half second gets two pixel statistics, computed on consecutive full-resolution frames:
  - ``identical``: share of pixels exactly equal to the previous frame. Digital graphics and
    animation leave most pixels untouched; a camera always has sensor/compression noise.
  - ``grain``: share of pixels with faint micro-texture (|Laplacian| in 1..5), i.e. sensor grain.
  plus mean brightness.
* A window is *graphic* when it is frozen and grainless (identical >= 0.9, grain <= 0.06), or bright
  and frozen (brightness >= 150, identical >= 0.7, grain <= 0.25) — a camera at that brightness shows
  grain or movement. Dark night footage compresses to many identical pixels too, but keeps grain
  (measured 0.09-0.24) and stays dark, so it is not flagged.
* A shot (between hard cuts) of at least ``min_seconds`` whose windows are >= ``min_share`` graphic is
  an insert. Very short shots squeezed between an insert and the next cut (transitions) join it.

``apply`` removes the inserts from edit_decisions (backup kept) and retimes the SRT by source time.
Inserts are reported with their evidence; nothing is removed silently.
"""

from __future__ import annotations

import json
import os
import re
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

WINDOW = 0.5
CUT_DIFF = 30.0          # mean |diff| on a 160x90 grey thumbnail; motion inside a shot stays well below


def window_is_graphic(identical: float, grain: float, brightness: float) -> bool:
    if identical >= 0.9 and grain <= 0.06:
        return True
    return brightness >= 150 and identical >= 0.7 and grain <= 0.25


def measure(video: str, start: float, end: float) -> tuple[list[float], list[dict]]:
    """Hard cuts (seconds) and per-window stats between start and end (source time)."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start - 0.2) * 1000)
    prev_g = prev_t = None
    cuts: list[float] = []
    acc: dict[int, list[tuple[float, float, float]]] = {}
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > end:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(g, (160, 90)).astype(np.int16)
        if prev_g is not None and t >= start:
            if np.abs(thumb - prev_t).mean() > CUT_DIFF:
                cuts.append(round(t, 3))
            same = float((g == prev_g).mean())
            lap = np.abs(cv2.Laplacian(g, cv2.CV_16S))
            grain = float(((lap > 0) & (lap < 6)).mean())
            acc.setdefault(int((t - start) // WINDOW), []).append((same, grain, float(g.mean())))
        prev_g, prev_t = g, thumb
    cap.release()
    windows = []
    for k in sorted(acc):
        v = np.array(acc[k])
        ident, grain, bright = float(np.median(v[:, 0])), float(np.median(v[:, 1])), float(v[:, 2].mean())
        windows.append({"t": round(start + k * WINDOW, 3), "identical": round(ident, 3), "grain": round(grain, 3),
                        "brightness": round(bright, 1), "graphic": window_is_graphic(ident, grain, bright)})
    return cuts, windows


def find_inserts(cuts: list[float], windows: list[dict], start: float, end: float,
                 min_seconds: float = 1.5, min_share: float = 0.6, absorb: float = 0.6) -> list[dict]:
    edges = [start] + [c for c in cuts if start < c < end] + [end]
    shots = []
    for a, b in zip(edges, edges[1:]):
        ws = [w for w in windows if a <= w["t"] + WINDOW / 2 < b]
        share = sum(w["graphic"] for w in ws) / len(ws) if ws else 0.0
        shots.append({"start": a, "end": b, "share": round(share, 2), "windows": len(ws)})
    flagged = [s["end"] - s["start"] >= min_seconds and s["share"] >= min_share for s in shots]
    # transitions: a very short shot right after/before an insert belongs to it
    for i, s in enumerate(shots):
        if not flagged[i] and s["end"] - s["start"] < absorb and (
                (i > 0 and flagged[i - 1]) or (i + 1 < len(shots) and flagged[i + 1])):
            flagged[i] = True
    inserts: list[dict] = []
    for s, f in zip(shots, flagged):
        if not f:
            continue
        if inserts and abs(inserts[-1]["end"] - s["start"]) < 1e-6:
            inserts[-1]["end"] = s["end"]
            inserts[-1]["shots"].append(s)
        else:
            inserts.append({"start": s["start"], "end": s["end"], "shots": [s]})
    for ins in inserts:
        ins["seconds"] = round(ins["end"] - ins["start"], 3)
        ins["reason"] = ("graphic shot between hard cuts: frozen, grainless or bright-and-frozen pixels in "
                         f"{max(x['share'] for x in ins['shots']):.0%} of its windows")
    return inserts


def subtract(cuts: list[dict], inserts: list[dict], min_keep: float = 0.3) -> list[dict]:
    """Remove insert intervals (source time) from cuts; pieces shorter than min_keep are dropped."""
    out = []
    for c in cuts:
        pieces = [(c["in_seconds"], c["out_seconds"])]
        for ins in inserts:
            nxt = []
            for a, b in pieces:
                if ins["end"] <= a or ins["start"] >= b:
                    nxt.append((a, b))
                    continue
                if ins["start"] - a >= min_keep:
                    nxt.append((a, ins["start"]))
                if b - ins["end"] >= min_keep:
                    nxt.append((ins["end"], b))
            pieces = nxt
        for n, (a, b) in enumerate(pieces):
            piece = dict(c, in_seconds=round(a, 3), out_seconds=round(b, 3))
            if len(pieces) > 1:
                piece["id"] = f"{c.get('id', 'cut')}-{n + 1}"
            out.append(piece)
    return out


_CUE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def _sec(h, m, s, f) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(f) / 10 ** len(f)


def _fmt(t: float) -> str:
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def _timeline(cuts: list[dict]) -> list[tuple[float, float, float, float]]:
    tl, o = [], 0.0
    for c in cuts:
        sp = float(c.get("speed", 1.0) or 1.0)
        tl.append((o, c["in_seconds"], c["out_seconds"], sp))
        o += (c["out_seconds"] - c["in_seconds"]) / sp
    return tl


def remap_srt_by_source(text: str, old_cuts: list[dict], new_cuts: list[dict]) -> str:
    """Retime cues by source time: a cue inside a removed stretch is dropped, one across an edge is clamped.

    Works when the number of cuts changes (a cut split around an insert), unlike index-based remaps.
    """
    old_tl, new_tl = _timeline(old_cuts), _timeline(new_cuts)

    def src(t):
        for o, a, b, sp in old_tl:
            if o - 1e-6 <= t <= o + (b - a) / sp + 1e-6:
                return a + (t - o) * sp
        return None

    def out_span(sa, sb):
        best = None
        for o, a, b, sp in new_tl:
            lo, hi = max(sa, a), min(sb, b)
            if hi - lo > 1e-3 and (best is None or hi - lo > best[1] - best[0]):
                best = (o + (lo - a) / sp, o + (hi - a) / sp)
        return best

    kept = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        idx = next((i for i, l in enumerate(lines) if _CUE.search(l)), None)
        if idx is None:
            continue
        g = _CUE.search(lines[idx]).groups()
        sa, sb = src(_sec(*g[:4])), src(_sec(*g[4:]))
        if sa is None or sb is None:
            continue
        span = out_span(sa, sb)
        if not span:
            continue
        kept.append(f"{_fmt(span[0])} --> {_fmt(span[1])}\n" + "\n".join(lines[idx + 1:]))
    return "\n\n".join(f"{i + 1}\n{c}" for i, c in enumerate(kept)) + "\n"


class InsertDetect(BaseTool):
    name = "insert_detect"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "video_analysis"
    provider = "opencv"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["python:cv2", "python:numpy"]
    install_instructions = "pip install opencv-python-headless numpy"
    agent_skills = []
    capabilities = ["insert_detection", "ad_removal"]

    input_schema = {
        "type": "object",
        "required": ["operation"],
        "properties": {
            "operation": {"type": "string", "enum": ["detect", "apply"]},
            "video_path": {"type": "string", "description": "Source video (detect)."},
            "start_seconds": {"type": "number"},
            "end_seconds": {"type": "number"},
            "edit_decisions_path": {"type": "string", "description": "apply: remove inserts from these cuts."},
            "project_dir": {"type": "string", "description": "Base for relative subtitles.source."},
            "min_seconds": {"type": "number", "default": 1.5},
            "min_share": {"type": "number", "default": 0.6},
            "dry_run": {"type": "boolean", "default": False},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=1, network_required=False)
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=[])
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["operation", "video_path", "start_seconds", "end_seconds", "edit_decisions_path"]
    side_effects = ["apply: rewrites edit_decisions cuts (backup *.pre-insert.json) and the SRT (backup *.pre-insert)"]
    user_visible_verification = ["Watch the junctions where inserts were removed."]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        try:
            data = self._apply(inputs) if inputs["operation"] == "apply" else self._detect(
                inputs["video_path"], float(inputs.get("start_seconds", 0)), float(inputs["end_seconds"]), inputs)
        except (OSError, RuntimeError, KeyError, ValueError) as e:
            return ToolResult(success=False, error=f"{type(e).__name__}: {e}")
        return ToolResult(success=True, data=data, duration_seconds=round(time.time() - started, 2))

    def _detect(self, video, start, end, inputs) -> dict:
        cuts, windows = measure(video, start, end)
        ins = find_inserts(cuts, windows, start, end, float(inputs.get("min_seconds", 1.5)),
                           float(inputs.get("min_share", 0.6)))
        return {"video": video, "range": [start, end], "hard_cuts": cuts, "inserts": ins, "windows": windows}

    def _apply(self, inputs) -> dict:
        ed_path = Path(inputs["edit_decisions_path"])
        ed = json.loads(ed_path.read_text(encoding="utf-8"))
        project_dir = Path(inputs.get("project_dir") or ed_path.parent.parent)
        old = ed["cuts"]
        found = []
        for c in old:
            src = c["source"] if os.path.isabs(c["source"]) else str(project_dir / c["source"])
            d = self._detect(src, c["in_seconds"], c["out_seconds"], inputs)
            found.extend(dict(i, cut=c.get("id"), source=src) for i in d["inserts"])
        new = []
        for c in old:
            new.extend(subtract([c], [i for i in found if i["cut"] == c.get("id")]))
        data = {"inserts": found, "cuts_before": len(old), "cuts_after": len(new),
                "seconds_removed": round(sum(i["seconds"] for i in found), 3), "changed": bool(found)}
        if inputs.get("dry_run") or not found:
            return data
        sub = (ed.get("subtitles") or {}).get("source")
        sub_path = None
        if sub:
            sub_path = Path(sub) if os.path.isabs(sub) else project_dir / sub
            if not sub_path.exists():
                sub_path = None
        new_sub = remap_srt_by_source(sub_path.read_text(encoding="utf-8"), old, new) if sub_path else None
        meta = ed.get("metadata") if isinstance(ed.get("metadata"), dict) else {}
        hist = meta.get("insert_detect") if isinstance(meta.get("insert_detect"), list) else []
        hist.append({"tool": f"{self.name}@{self.version}",
                     "removed": [{k: i[k] for k in ("start", "end", "seconds", "reason")} for i in found]})
        meta["insert_detect"] = hist
        ed["metadata"], ed["cuts"] = meta, new
        shutil.copyfile(ed_path, ed_path.with_suffix(".pre-insert.json"))
        tmp = ed_path.with_name(ed_path.name + ".tmp")
        tmp.write_text(json.dumps(ed, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, ed_path)
        if sub_path:
            shutil.copyfile(sub_path, sub_path.with_name(sub_path.name + ".pre-insert"))
            tmp = sub_path.with_name(sub_path.name + ".tmp")
            tmp.write_text(new_sub, encoding="utf-8")
            os.replace(tmp, sub_path)
            data["subtitles"] = str(sub_path)
        return data


if __name__ == "__main__":  # python -m tools.video.insert_detect '<json inputs>'
    import sys
    r = InsertDetect().execute(json.loads(sys.argv[1]))
    out = r.data if r.success else {"error": r.error}
    if r.success and "windows" in out:
        out = dict(out, windows=f"{len(out['windows'])} windows")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    sys.exit(0 if r.success else 1)
