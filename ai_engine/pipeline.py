from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any
import time

import cv2
import numpy as np
import shutil
import subprocess

from ai_engine.config import DEFAULT_SETTINGS, EngineSettings
from ai_engine.detector import PlateDetection, YoloPlateDetector
from ai_engine.fusion import PlateObservation, fuse_plate_observations, normalize_plate_text
from ai_engine.image_io import read_image, write_image
from ai_engine.legacy_recognizer import LegacyKerasPlateRecognizer, RecognitionResult
from ai_engine.plate_align import PLATE_TARGET_HEIGHT, PLATE_TARGET_WIDTH, build_plate_candidates, is_plate_like_image
from ai_engine.records import filter_searchable_vehicle_records, is_valid_plate_text, merge_vehicle_records
from ai_engine.torch_recognizer import TorchCrnnPlateRecognizer
from ai_engine.tracking import Box, SimpleTracker, iou


class PlateTrackEngine:
    def __init__(self, settings: EngineSettings = DEFAULT_SETTINGS):
        self.settings = settings
        self.settings.prepare_runtime_dirs()
        self._detector: YoloPlateDetector | None = None
        self._recognizer: TorchCrnnPlateRecognizer | LegacyKerasPlateRecognizer | None = None

    @property
    def detector(self) -> YoloPlateDetector:
        if self._detector is None:
            self._detector = YoloPlateDetector(self.settings.detector_weights)
            self._detector.warmup()
        return self._detector

    @property
    def recognizer(self) -> TorchCrnnPlateRecognizer | LegacyKerasPlateRecognizer:
        if self._recognizer is None:
            if self.settings.recognizer_weights.exists():
                self._recognizer = TorchCrnnPlateRecognizer(self.settings.recognizer_weights, device=self.settings.device)
            else:
                self._recognizer = LegacyKerasPlateRecognizer(self.settings.legacy_recognizer_weights)
            self._recognizer.warmup()
        return self._recognizer

    @property
    def recognizer_name(self) -> str:
        if self._recognizer is not None:
            return getattr(self._recognizer, "name", "legacy_keras_7char")
        if self.settings.recognizer_weights.exists():
            return TorchCrnnPlateRecognizer.name
        return "legacy_keras_7char"

    def recognize_image(self, image_path: str | Path, task_id: str | None = None) -> dict[str, Any]:
        start = time.perf_counter()
        image = read_image(image_path)
        observations = self._recognize_frame(
            image,
            frame_index=0,
            timestamp=0.0,
            task_id=task_id,
            tracker=None,
            detector_confidence=self.settings.image_detector_confidence,
        )
        annotated_image_path = self._write_preview(
            self._draw_annotated_frame(image, observations, observations, timestamp=0.0),
            task_id,
            0,
            variant="annotated",
        )
        tracks = self._tracks_from_observations(observations, task_kind="image")
        return {
            "kind": "image",
            "source_path": str(image_path),
            "tracks": tracks,
            "observations": [asdict(item) for item in observations],
            "annotated_image_path": annotated_image_path,
            "summary": {
                "track_count": len(tracks),
                "observation_count": len(observations),
                "annotated_image_path": annotated_image_path,
                "recognizer": self.recognizer_name,
                "legacy_recognizer": self.recognizer_name == "legacy_keras_7char",
                "elapsed_seconds": round(time.perf_counter() - start, 3),
            },
            "warnings": self._recognizer_warnings(),
        }

    def analyze_video(
        self,
        video_path: str | Path,
        task_id: str | None = None,
        sample_fps: float = 2.0,
        max_frames: int = 240,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_interval = max(1, int(round(fps / max(sample_fps, 0.1))))
        tracker = SimpleTracker(iou_threshold=0.30, max_missed=max(2, int(sample_fps * 2)))
        all_observations: list[PlateObservation] = []
        sampled_frames = 0
        frame_index = -1
        annotated_writer, annotated_video_path = self._open_annotated_writer(
            task_id=task_id,
            sample_fps=sample_fps,
            frame_size=(
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            ),
        )

        while sampled_frames < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % frame_interval != 0:
                continue
            timestamp = frame_index / max(fps, 1e-6)
            observations = self._recognize_frame(frame, frame_index=frame_index, timestamp=timestamp, task_id=task_id, tracker=tracker)
            all_observations.extend(observations)
            raw_preview_path = self._write_preview(frame, task_id, frame_index, variant="raw")
            annotated_frame = self._draw_annotated_frame(frame, observations, all_observations, timestamp)
            if annotated_writer is not None:
                annotated_writer.write(annotated_frame)
            annotated_preview_path = self._write_preview(annotated_frame, task_id, frame_index, variant="annotated")
            sampled_frames += 1
            if event_callback is not None:
                event_callback(
                    {
                        "type": "progress",
                        "frame_index": frame_index,
                        "timestamp": timestamp,
                        "sampled_frames": sampled_frames,
                        "max_frames": max_frames,
                        "total_frames": total_frames,
                        "progress": min(sampled_frames / max(max_frames, 1), 1.0),
                        "raw_preview_path": raw_preview_path,
                        "annotated_preview_path": annotated_preview_path,
                        "preview_path": annotated_preview_path,
                        "observations": [asdict(item) for item in observations],
                        "tracks": self._tracks_from_observations(all_observations, task_kind="video"),
                    }
                )

        capture.release()
        if annotated_writer is not None:
            annotated_writer.release()
            annotated_video_path = self._finalize_annotated_video(annotated_video_path)
        tracks = self._tracks_from_observations(all_observations, task_kind="video")
        return {
            "kind": "video",
            "source_path": str(video_path),
            "tracks": tracks,
            "observations": [asdict(item) for item in all_observations],
            "annotated_video_path": annotated_video_path,
            "summary": {
                "fps": fps,
                "sample_fps": sample_fps,
                "sampled_frames": sampled_frames,
                "total_frames": total_frames,
                "track_count": len(tracks),
                "observation_count": len(all_observations),
                "annotated_video_path": annotated_video_path,
                "recognizer": self.recognizer_name,
                "legacy_recognizer": self.recognizer_name == "legacy_keras_7char",
                "elapsed_seconds": round(time.perf_counter() - start, 3),
            },
            "warnings": self._recognizer_warnings(),
        }

    def _recognize_frame(
        self,
        image: np.ndarray,
        *,
        frame_index: int,
        timestamp: float,
        task_id: str | None,
        tracker: SimpleTracker | None,
        detector_confidence: float | None = None,
    ) -> list[PlateObservation]:
        detections = self._detect_or_whole_plate(image, conf=detector_confidence)
        tracked = None
        if tracker is not None:
            tracked = tracker.update([detection.box for detection in detections], frame_index=frame_index)

        observations: list[PlateObservation] = []
        for index, detection in enumerate(detections):
            candidates = build_plate_candidates(image, detection.box)
            predictions = self.recognizer.predict(candidates)
            track_id = tracked[index].track_id if tracked is not None and index < len(tracked) else index + 1
            center = _box_center(detection.box)
            best = max(predictions, key=lambda item: (item.avg_confidence, item.min_confidence)) if predictions else None
            if best is not None:
                snapshot_path = self._write_snapshot(best, task_id, track_id, frame_index)
                raw_text = normalize_plate_text(best.raw_text)
                text = raw_text if self._is_searchable_prediction(best) else ""
                confidence = best.avg_confidence
                min_confidence = best.min_confidence
            else:
                snapshot_path = self._write_snapshot_image(candidates[0], task_id, track_id, frame_index)
                raw_text = ""
                text = ""
                confidence = 0.0
                min_confidence = None
            observations.append(
                PlateObservation(
                    text=text,
                    confidence=confidence,
                    min_confidence=min_confidence,
                    raw_text=raw_text,
                    timestamp=timestamp,
                    frame_index=frame_index,
                    track_id=track_id,
                    snapshot_path=snapshot_path,
                    bbox=detection.box.as_tuple(),
                    center=center,
                )
            )
        return observations

    def _detect_or_whole_plate(self, image: np.ndarray, conf: float | None = None) -> list[PlateDetection]:
        if is_plate_like_image(image):
            height, width = image.shape[:2]
            return [PlateDetection(Box(0, 0, float(width), float(height)), confidence=1.0, class_id=0)]
        return _dedupe_detections(
            self.detector.detect(image, conf=self.settings.detector_confidence if conf is None else conf)
        )

    def _is_searchable_prediction(self, prediction: RecognitionResult) -> bool:
        text = normalize_plate_text(prediction.raw_text)
        return (
            is_valid_plate_text(text)
            and float(prediction.avg_confidence) >= self.settings.ocr_avg_confidence
            and float(prediction.min_confidence) >= self.settings.ocr_min_confidence
        )

    def _write_snapshot(self, prediction: RecognitionResult, task_id: str | None, track_id: int, frame_index: int) -> str:
        return self._write_snapshot_image(prediction.image, task_id, track_id, frame_index)

    def _write_snapshot_image(self, image: np.ndarray, task_id: str | None, track_id: int, frame_index: int) -> str:
        task_part = task_id or "adhoc"
        filename = f"track_{track_id}_frame_{frame_index}.jpg"
        path = self.settings.snapshot_dir / task_part / filename
        return write_image(path, image)

    def _write_preview(self, image: np.ndarray, task_id: str | None, frame_index: int, *, variant: str = "annotated") -> str:
        task_part = task_id or "adhoc"
        prefix = "raw" if variant == "raw" else "annotated"
        path = self.settings.preview_dir / task_part / f"{prefix}_frame_{frame_index}.jpg"
        return write_image(path, image)

    def _open_annotated_writer(
        self,
        *,
        task_id: str | None,
        sample_fps: float,
        frame_size: tuple[int, int],
    ):
        if frame_size[0] <= 0 or frame_size[1] <= 0:
            return None, ""
        task_part = task_id or "adhoc"
        directory = self.settings.annotated_video_dir / task_part
        directory.mkdir(parents=True, exist_ok=True)
        output_fps = max(float(sample_fps), 0.2)
        mp4_path = directory / "annotated_raw.mp4"
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, frame_size)
        if writer.isOpened():
            return writer, str(mp4_path)
        writer.release()
        avi_path = directory / "annotated.avi"
        writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), output_fps, frame_size)
        if writer.isOpened():
            return writer, str(avi_path)
        writer.release()
        return None, ""

    def _finalize_annotated_video(self, annotated_video_path: str) -> str:
        source_path = Path(annotated_video_path)
        if not source_path.exists():
            return ""
        final_path = source_path.with_name("annotated.mp4")
        if self._transcode_to_browser_mp4(source_path, final_path):
            if source_path != final_path and source_path.exists():
                source_path.unlink(missing_ok=True)
            return str(final_path)
        if source_path != final_path:
            shutil.copyfile(source_path, final_path)
        return str(final_path)

    @staticmethod
    def _transcode_to_browser_mp4(source_path: Path, final_path: Path) -> bool:
        try:
            import imageio_ffmpeg
        except ImportError:
            return False
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(source_path),
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_path),
        ]
        try:
            subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except (OSError, subprocess.CalledProcessError):
            return False
        return final_path.exists() and final_path.stat().st_size > 0

    def _draw_annotated_frame(
        self,
        frame: np.ndarray,
        current_observations: list[PlateObservation],
        all_observations: list[PlateObservation],
        timestamp: float,
    ) -> np.ndarray:
        canvas = frame.copy()
        routes: dict[int, list[tuple[int, int]]] = {}
        for observation in all_observations:
            center = _observation_center(observation)
            if center is None:
                continue
            routes.setdefault(int(observation.track_id or 1), []).append((int(round(center[0])), int(round(center[1]))))

        for track_id, points in routes.items():
            color = _track_color(track_id)
            for start_point, end_point in zip(points, points[1:]):
                cv2.line(canvas, start_point, end_point, color, 2, lineType=cv2.LINE_AA)

        for observation in current_observations:
            if observation.bbox is None:
                continue
            x1, y1, x2, y2 = [int(round(value)) for value in observation.bbox]
            track_id = int(observation.track_id or 1)
            color = _track_color(track_id)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"#{track_id} {observation.text or 'UNREAD'} {observation.confidence:.2f}"
            label_y = max(18, y1 - 8)
            cv2.putText(canvas, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"time {timestamp:.2f}s",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas

    @staticmethod
    def _tracks_from_observations(observations: list[PlateObservation], task_kind: str = "video") -> list[dict[str, Any]]:
        grouped: dict[int, list[PlateObservation]] = {}
        for observation in observations:
            track_id = int(observation.track_id or 1)
            grouped.setdefault(track_id, []).append(observation)

        if len(grouped) == 1 and observations:
            grouped = {}
            for observation in observations:
                track_id = int(observation.track_id or (_track_id_from_snapshot(observation.snapshot_path) or 1))
                grouped.setdefault(track_id, []).append(observation)

        tracks = []
        for track_id, items in sorted(grouped.items()):
            fused = fuse_plate_observations(items)
            route = [_observation_center(item) for item in items]
            route = [point for point in route if point is not None]
            tracks.append(
                {
                    "track_id": track_id,
                    "plate_text": fused.text,
                    "confidence": fused.confidence,
                    "start_time": fused.start_time,
                    "end_time": fused.end_time,
                    "start_frame": int(min(item.frame_index for item in items)),
                    "end_frame": int(max(item.frame_index for item in items)),
                    "observation_count": len(items),
                    "best_snapshot_path": fused.best_snapshot_path,
                    "source_track_ids": [track_id],
                    "route": [[round(point[0], 3), round(point[1], 3)] for point in route],
                    "direction": _direction_from_route(route),
                    "recognizer": "multi_frame_fusion",
                }
            )
        return filter_searchable_vehicle_records(merge_vehicle_records(tracks), task_kind=task_kind)

    def _recognizer_warnings(self) -> list[str]:
        if self.recognizer_name != "legacy_keras_7char":
            return ["当前 OCR 使用 CBLPRD 训练得到的 CRNN+CTC 权重；检测器使用配置的车牌检测权重。"]
        return [
            "当前 OCR 使用兼容 Keras 7 位车牌识别器。",
            "建议使用 CBLPRD 训练得到的 CRNN+CTC 权重作为默认识别器。",
        ]


def _track_id_from_snapshot(snapshot_path: str | None) -> int | None:
    if not snapshot_path:
        return None
    name = Path(snapshot_path).name
    if not name.startswith("track_"):
        return None
    try:
        return int(name.split("_")[1])
    except (IndexError, ValueError):
        return None


def _dedupe_detections(detections: list[PlateDetection], iou_threshold: float = 0.55) -> list[PlateDetection]:
    kept: list[PlateDetection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if any(iou(detection.box, existing.box) > iou_threshold for existing in kept):
            continue
        kept.append(detection)
    return kept


def _box_center(box: Box) -> tuple[float, float]:
    return ((box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0)


def _observation_center(observation: PlateObservation) -> tuple[float, float] | None:
    if observation.center is not None:
        return observation.center
    if observation.bbox is None:
        return None
    x1, y1, x2, y2 = observation.bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _direction_from_route(route: list[tuple[float, float]]) -> str:
    if len(route) < 2:
        return ""
    dx = route[-1][0] - route[0][0]
    dy = route[-1][1] - route[0][1]
    if abs(dx) >= abs(dy):
        return "向右" if dx >= 0 else "向左"
    return "向下" if dy >= 0 else "向上"


def _track_color(track_id: int) -> tuple[int, int, int]:
    palette = [
        (66, 135, 245),
        (37, 176, 108),
        (241, 166, 42),
        (198, 91, 223),
        (41, 189, 201),
        (230, 85, 85),
    ]
    return palette[(track_id - 1) % len(palette)]
