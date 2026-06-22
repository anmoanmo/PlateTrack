from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class TrackedBox:
    track_id: int
    box: Box
    frame_index: int


@dataclass
class _TrackState:
    track_id: int
    box: Box
    last_frame_index: int
    missed: int = 0


def iou(left: Box, right: Box) -> float:
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    intersection = Box(x1, y1, x2, y2).area()
    union = left.area() + right.area() - intersection
    if union <= 0:
        return 0.0
    return intersection / union


class SimpleTracker:
    """用于本地小规模冒烟测试和 CPU MVP 的贪心 IoU 跟踪器。"""

    def __init__(self, iou_threshold: float = 0.35, max_missed: int = 3):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_track_id = 1
        self._tracks: list[_TrackState] = []

    def update(self, boxes: list[Box], frame_index: int) -> list[TrackedBox]:
        assignments: list[TrackedBox] = []
        used_track_ids: set[int] = set()

        for box in boxes:
            best_track = None
            best_iou = 0.0
            for track in self._tracks:
                if track.track_id in used_track_ids:
                    continue
                score = iou(track.box, box)
                if score > best_iou:
                    best_iou = score
                    best_track = track

            if best_track is not None and best_iou >= self.iou_threshold:
                best_track.box = box
                best_track.last_frame_index = frame_index
                best_track.missed = 0
                used_track_ids.add(best_track.track_id)
                assignments.append(TrackedBox(best_track.track_id, box, frame_index))
                continue

            track = _TrackState(self._next_track_id, box, frame_index, missed=0)
            self._next_track_id += 1
            self._tracks.append(track)
            used_track_ids.add(track.track_id)
            assignments.append(TrackedBox(track.track_id, box, frame_index))

        for track in self._tracks:
            if track.track_id not in used_track_ids:
                track.missed += 1
        self._tracks = [track for track in self._tracks if track.missed <= self.max_missed]
        return assignments
