"""Face tracking tool using MediaPipe Face Mesh.

Tracks face bounding boxes, landmarks, and head pose across video frames.
Outputs per-frame face data as JSON — used by auto_reframe, face_enhance,
and other tools that need to know where the speaker's face is.

Falls back to OpenCV Haar cascade if MediaPipe is not installed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolStability,
    ToolStatus,
    ToolTier,
)


class FaceTracker(BaseTool):
    name = "face_tracker"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "analysis"
    provider = "mediapipe"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg"]
    install_instructions = (
        "For best results install MediaPipe:\n"
        "pip install mediapipe opencv-python\n\n"
        "Falls back to OpenCV Haar cascade (ships with opencv-python)."
    )
    agent_skills = ["ffmpeg"]

    capabilities = [
        "face_detection",
        "face_tracking",
        "face_bounding_box",
        "head_pose_estimation",
    ]

    input_schema = {
        "type": "object",
        "required": ["input_path"],
        "properties": {
            "input_path": {"type": "string"},
            "output_path": {
                "type": "string",
                "description": "Path for face tracking JSON output",
            },
            "sample_fps": {
                "type": "number",
                "default": 5,
                "description": "Frames per second to sample (lower = faster, less precise)",
            },
            "min_detection_confidence": {
                "type": "number",
                "default": 0.5,
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "max_faces": {
                "type": "integer",
                "default": 1,
                "minimum": 1,
                "maximum": 10,
                "description": (
                    "When > 1 (MediaPipe paths only), each sampled frame also "
                    "gets an `all_faces` list (up to this many faces, sorted "
                    "left to right) with bbox, confidence and `mouth_activity`: "
                    "motion in the mouth region relative to the eye band between "
                    "consecutive frames (0 = still, higher = mouth moving). Used "
                    "by auto_reframe's group / active-speaker framing."
                ),
            },
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "frame_count": {"type": "integer"},
            "face_detected_count": {"type": "integer"},
            "video_width": {"type": "integer"},
            "video_height": {"type": "integer"},
            "fps": {"type": "number"},
            "duration_seconds": {"type": "number"},
            "faces": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "frame_index": {"type": "integer"},
                        "timestamp_seconds": {"type": "number"},
                        "bbox": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "width": {"type": "number"},
                                "height": {"type": "number"},
                            },
                        },
                    },
                },
            },
        },
    }

    resource_profile = ResourceProfile(cpu_cores=2, ram_mb=1024, vram_mb=0, disk_mb=100)
    idempotency_key_fields = ["input_path", "sample_fps", "min_detection_confidence"]
    side_effects = ["writes face tracking JSON to output_path"]
    user_visible_verification = [
        "Spot-check bounding boxes against video frames",
    ]

    fallback_tools = []

    # MediaPipe Tasks face detector (BlazeFace short range). Newer mediapipe
    # wheels (>= 0.10.30, 1.x) dropped the legacy `solutions` API but ship the
    # Tasks API, which needs this model file. Override with
    # OPENMONTAGE_FACE_MODEL; otherwise it is fetched once into the cache.
    TASKS_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    )

    def _tasks_model_path(self) -> Path:
        import os
        env = os.environ.get("OPENMONTAGE_FACE_MODEL")
        if env:
            return Path(env)
        return Path.home() / ".cache" / "openmontage" / "models" / "blaze_face_short_range.tflite"

    def _has_mediapipe_solutions(self) -> bool:
        try:
            import mediapipe
            return hasattr(mediapipe, "solutions")
        except ImportError:
            return False

    def _has_mediapipe_tasks(self) -> bool:
        try:
            from mediapipe.tasks.python import vision
            return hasattr(vision, "FaceDetector")
        except ImportError:
            return False

    def _has_mediapipe(self) -> bool:
        # Legacy solutions API (mediapipe <= 0.10.21) or the Tasks API (newer).
        return self._has_mediapipe_solutions() or self._has_mediapipe_tasks()

    def _ensure_tasks_model(self) -> Path:
        path = self._tasks_model_path()
        if not path.exists():
            import urllib.request
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(self.TASKS_MODEL_URL, tmp)
            tmp.replace(path)
        return path

    def _has_opencv(self) -> bool:
        try:
            import cv2  # noqa: F401
            return True
        except ImportError:
            return False

    def get_status(self) -> ToolStatus:
        if self._has_mediapipe() and self._has_opencv():
            return ToolStatus.AVAILABLE
        if self._has_opencv():
            return ToolStatus.DEGRADED
        return ToolStatus.UNAVAILABLE

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        input_path = Path(inputs["input_path"])
        if not input_path.exists():
            return ToolResult(success=False, error=f"Input not found: {input_path}")

        if not self._has_opencv():
            return ToolResult(
                success=False,
                error="opencv-python is required. Install: pip install opencv-python",
            )

        output_path = Path(
            inputs.get("output_path", str(input_path.with_suffix(".faces.json")))
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sample_fps = inputs.get("sample_fps", 5)
        confidence = inputs.get("min_detection_confidence", 0.5)
        max_faces = max(1, int(inputs.get("max_faces", 1)))

        start = time.time()

        if self._has_mediapipe_solutions():
            method = "mediapipe"
            result_data = self._track_mediapipe(input_path, sample_fps, confidence, max_faces=max_faces)
        elif self._has_mediapipe_tasks():
            method = "mediapipe_tasks"
            try:
                result_data = self._track_mediapipe_tasks(
                    input_path, sample_fps, confidence, max_faces=max_faces
                )
            except Exception as exc:  # model fetch/load failure -> honest fallback
                method = f"opencv_haar (mediapipe_tasks failed: {exc})"
                result_data = self._track_opencv(input_path, sample_fps)
        else:
            method = "opencv_haar"
            result_data = self._track_opencv(input_path, sample_fps)

        elapsed = time.time() - start

        output_path.write_text(json.dumps(result_data, indent=2), encoding="utf-8")

        return ToolResult(
            success=True,
            data={
                "output": str(output_path),
                "video_width": result_data["video_width"],
                "video_height": result_data["video_height"],
                "fps": result_data["fps"],
                "duration_seconds": result_data["duration_seconds"],
                "frames_sampled": result_data["frame_count"],
                "faces_detected": result_data["face_detected_count"],
                "method": method,
            },
            artifacts=[str(output_path)],
            duration_seconds=round(elapsed, 2),
        )

    def _track_mediapipe(
        self, input_path: Path, sample_fps: float, confidence: float, max_faces: int = 1
    ) -> dict:
        import cv2
        import mediapipe as mp

        mp_face = mp.solutions.face_detection
        cap = cv2.VideoCapture(str(input_path))

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps if video_fps > 0 else 0

        # Calculate frame sampling interval
        sample_interval = max(1, int(video_fps / sample_fps))

        faces_data: list[dict] = []
        frame_idx = 0
        sampled = 0
        prev_frame = None

        with mp_face.FaceDetection(
            model_selection=1,  # 1 = full range (up to 5m), 0 = short range (up to 2m)
            min_detection_confidence=confidence,
        ) as detector:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % sample_interval == 0:
                    sampled += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = detector.process(rgb)

                    if results.detections:
                        # Use the highest-confidence detection
                        det = max(
                            results.detections,
                            key=lambda d: d.score[0],
                        )
                        bbox = det.location_data.relative_bounding_box
                        faces_data.append({
                            "frame_index": frame_idx,
                            "timestamp_seconds": round(frame_idx / video_fps, 3),
                            "confidence": round(det.score[0], 3),
                            "bbox": {
                                "x": round(bbox.xmin, 4),
                                "y": round(bbox.ymin, 4),
                                "width": round(bbox.width, 4),
                                "height": round(bbox.height, 4),
                            },
                        })
                        if max_faces > 1:
                            dets = sorted(results.detections, key=lambda d: -d.score[0])[:max_faces]
                            faces_data[-1]["all_faces"] = self._all_faces(
                                [
                                    (
                                        (
                                            d.location_data.relative_bounding_box.xmin,
                                            d.location_data.relative_bounding_box.ymin,
                                            d.location_data.relative_bounding_box.width,
                                            d.location_data.relative_bounding_box.height,
                                        ),
                                        d.score[0],
                                        [(k.x, k.y) for k in d.location_data.relative_keypoints],
                                    )
                                    for d in dets
                                ],
                                frame, prev_frame,
                            )

                prev_frame = frame
                frame_idx += 1

        cap.release()

        return {
            "video_width": video_w,
            "video_height": video_h,
            "fps": round(video_fps, 2),
            "duration_seconds": round(duration, 3),
            "frame_count": sampled,
            "face_detected_count": len(faces_data),
            "faces": faces_data,
        }

    def _track_mediapipe_tasks(
        self, input_path: Path, sample_fps: float, confidence: float, max_faces: int = 1
    ) -> dict:
        """MediaPipe Tasks FaceDetector; same output shape as _track_mediapipe."""
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(self._ensure_tasks_model())),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=confidence,
            )
        )
        cap = cv2.VideoCapture(str(input_path))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps if video_fps > 0 else 0
        sample_interval = max(1, int(video_fps / sample_fps))
        faces_data: list[dict] = []
        frame_idx = 0
        sampled = 0
        prev_frame = None
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0:
                    sampled += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if result.detections:
                        det = max(result.detections, key=lambda d: d.categories[0].score)
                        b = det.bounding_box  # pixels
                        faces_data.append({
                            "frame_index": frame_idx,
                            "timestamp_seconds": round(frame_idx / video_fps, 3),
                            "confidence": round(det.categories[0].score, 3),
                            "bbox": {
                                "x": round(b.origin_x / video_w, 4),
                                "y": round(b.origin_y / video_h, 4),
                                "width": round(b.width / video_w, 4),
                                "height": round(b.height / video_h, 4),
                            },
                        })
                        if max_faces > 1:
                            dets = sorted(result.detections, key=lambda d: -d.categories[0].score)[:max_faces]
                            faces_data[-1]["all_faces"] = self._all_faces(
                                [
                                    (
                                        (
                                            d.bounding_box.origin_x / video_w,
                                            d.bounding_box.origin_y / video_h,
                                            d.bounding_box.width / video_w,
                                            d.bounding_box.height / video_h,
                                        ),
                                        d.categories[0].score,
                                        [(k.x, k.y) for k in (d.keypoints or [])],
                                    )
                                    for d in dets
                                ],
                                frame, prev_frame,
                            )
                prev_frame = frame
                frame_idx += 1
        finally:
            cap.release()
            detector.close()
        return {
            "video_width": video_w,
            "video_height": video_h,
            "fps": round(video_fps, 2),
            "duration_seconds": round(duration, 3),
            "frame_count": sampled,
            "face_detected_count": len(faces_data),
            "faces": faces_data,
        }

    @staticmethod
    def _region_motion(gray, prev_gray, cx: float, cy: float, w: float, h: float) -> float | None:
        """Mean absolute frame difference in a normalized box centred at (cx, cy)."""
        H, W = gray.shape[:2]
        x0, x1 = int(max(0.0, cx - w / 2) * W), int(min(1.0, cx + w / 2) * W)
        y0, y1 = int(max(0.0, cy - h / 2) * H), int(min(1.0, cy + h / 2) * H)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        a = gray[y0:y1, x0:x1].astype("float32")
        b = prev_gray[y0:y1, x0:x1].astype("float32")
        return float(abs(a - b).mean())

    def _all_faces(self, detections: list, frame, prev_frame) -> list[dict]:
        """Every detection with bbox, confidence and mouth_activity, left to right.

        mouth_activity = motion in a box around the mouth keypoint minus motion
        in the eye band, between the previous frame and this one, / 255. The
        eye-band term cancels camera shake and head motion, so a still face
        scores ~0 and a talking (or chewing/laughing) mouth scores higher.
        Keypoints follow BlazeFace order: 0/1 eyes, 2 nose, 3 mouth.
        """
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame is not None else None
        out = []
        for (x, y, w, h), score, kps in detections:
            if len(kps) >= 4:
                mx, my = kps[3]
                ex, ey = (kps[0][0] + kps[1][0]) / 2, (kps[0][1] + kps[1][1]) / 2
            else:
                mx, my = x + w / 2, y + h * 0.78
                ex, ey = x + w / 2, y + h * 0.38
            activity = None
            if prev_gray is not None and prev_gray.shape == gray.shape:
                mouth = self._region_motion(gray, prev_gray, mx, my, w * 0.5, h * 0.25)
                eyes = self._region_motion(gray, prev_gray, ex, ey, w * 0.6, h * 0.2)
                if mouth is not None and eyes is not None:
                    activity = round(max(0.0, mouth - eyes) / 255.0, 5)
            out.append({
                "bbox": {"x": round(x, 4), "y": round(y, 4), "width": round(w, 4), "height": round(h, 4)},
                "confidence": round(float(score), 3),
                "mouth_activity": activity,
            })
        out.sort(key=lambda f: f["bbox"]["x"])
        return out

    def _track_opencv(self, input_path: Path, sample_fps: float) -> dict:
        """Fallback: OpenCV Haar cascade face detection."""
        import cv2

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)

        cap = cv2.VideoCapture(str(input_path))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps if video_fps > 0 else 0

        sample_interval = max(1, int(video_fps / sample_fps))

        faces_data: list[dict] = []
        frame_idx = 0
        sampled = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_interval == 0:
                sampled += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detected = cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )

                if len(detected) > 0:
                    # Pick largest face
                    areas = [w * h for (_, _, w, h) in detected]
                    best_idx = areas.index(max(areas))
                    x, y, w, h = detected[best_idx]
                    faces_data.append({
                        "frame_index": frame_idx,
                        "timestamp_seconds": round(frame_idx / video_fps, 3),
                        "confidence": 0.0,  # Haar doesn't provide confidence
                        "bbox": {
                            "x": round(x / video_w, 4),
                            "y": round(y / video_h, 4),
                            "width": round(w / video_w, 4),
                            "height": round(h / video_h, 4),
                        },
                    })

            frame_idx += 1

        cap.release()

        return {
            "video_width": video_w,
            "video_height": video_h,
            "fps": round(video_fps, 2),
            "duration_seconds": round(duration, 3),
            "frame_count": sampled,
            "face_detected_count": len(faces_data),
            "faces": faces_data,
        }
