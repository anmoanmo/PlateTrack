from __future__ import annotations

from collections import OrderedDict
from typing import Any
import re

from ai_engine.fusion import normalize_plate_text


CHINESE_PLATE_PATTERN = re.compile(
    r"^[京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新][A-Z][A-HJ-NP-Z0-9]{5,6}$"
)
DEFAULT_MIN_CONFIDENCE = 0.50
DEFAULT_VIDEO_MIN_OBSERVATIONS = 2
DEFAULT_VIDEO_MIN_DURATION = 0.0


def is_valid_plate_text(text: str) -> bool:
    return bool(CHINESE_PLATE_PATTERN.match(normalize_plate_text(text)))


def filter_searchable_vehicle_records(
    records: list[dict[str, Any]],
    *,
    task_kind: str | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    video_min_observations: int = DEFAULT_VIDEO_MIN_OBSERVATIONS,
    video_min_duration: float = DEFAULT_VIDEO_MIN_DURATION,
) -> list[dict[str, Any]]:
    searchable: list[dict[str, Any]] = []
    for record in records:
        item = dict(record)
        is_searchable, reason = _searchable_status(
            item,
            task_kind=task_kind or str(item.get("task_kind", "") or ""),
            min_confidence=min_confidence,
            video_min_observations=video_min_observations,
            video_min_duration=video_min_duration,
        )
        if not is_searchable:
            continue
        item["is_searchable"] = True
        item.pop("diagnostic_reason", None)
        searchable.append(item)
    return searchable


def merge_vehicle_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
    for index, record in enumerate(records):
        item = dict(record)
        plate_key = normalize_plate_text(str(item.get("plate_text", "")))
        if plate_key and is_valid_plate_text(plate_key):
            group_key = ("plate", item.get("task_id"), plate_key)
        else:
            group_key = ("raw", item.get("task_id"), item.get("track_id"), index)
        groups.setdefault(group_key, []).append(item)
    return [_merge_group(items) for items in groups.values()]


def _searchable_status(
    item: dict[str, Any],
    *,
    task_kind: str,
    min_confidence: float,
    video_min_observations: int,
    video_min_duration: float,
) -> tuple[bool, str]:
    if not is_valid_plate_text(str(item.get("plate_text", ""))):
        return False, "invalid_plate_text"
    if _float_value(item, "confidence", 0.0) < min_confidence:
        return False, "low_confidence"
    if task_kind == "video":
        if _int_value(item, "observation_count", 0) < video_min_observations:
            return False, "too_few_observations"
        duration = _float_value(item, "end_time", 0.0) - _float_value(item, "start_time", 0.0)
        if duration < video_min_duration:
            return False, "too_short"
    return True, ""


def _merge_group(items: list[dict[str, Any]]) -> dict[str, Any]:
    if len(items) == 1:
        item = dict(items[0])
        plate_text = normalize_plate_text(str(item.get("plate_text", "")))
        if is_valid_plate_text(plate_text):
            item["plate_text"] = plate_text
        item["source_track_ids"] = _source_track_ids(item)
        return item

    ordered = sorted(
        items,
        key=lambda item: (
            _float_value(item, "start_time", 0.0),
            _int_value(item, "start_frame", 0),
            _int_value(item, "track_id", 0),
        ),
    )
    source_track_ids = sorted({track_id for item in ordered for track_id in _source_track_ids(item)})
    best = max(
        ordered,
        key=lambda item: (
            _float_value(item, "confidence", 0.0),
            1 if item.get("best_snapshot_path") else 0,
        ),
    )
    route = [point for item in ordered for point in _route_points(item.get("route"))]
    merged = dict(best)
    merged.update(
        {
            "track_id": min(source_track_ids) if source_track_ids else _int_value(best, "track_id", 1),
            "source_track_ids": source_track_ids,
            "plate_text": normalize_plate_text(str(best.get("plate_text", ""))),
            "confidence": _float_value(best, "confidence", 0.0),
            "start_time": min(_float_value(item, "start_time", 0.0) for item in ordered),
            "end_time": max(_float_value(item, "end_time", _float_value(item, "start_time", 0.0)) for item in ordered),
            "start_frame": min(_int_value(item, "start_frame", 0) for item in ordered),
            "end_frame": max(_int_value(item, "end_frame", _int_value(item, "start_frame", 0)) for item in ordered),
            "observation_count": sum(_int_value(item, "observation_count", 0) for item in ordered),
            "best_snapshot_path": best.get("best_snapshot_path") or "",
            "route": route,
            "direction": _direction_from_route(route),
            "recognizer": "multi_track_plate_merge",
        }
    )
    return merged


def _source_track_ids(item: dict[str, Any]) -> list[int]:
    values = item.get("source_track_ids")
    if isinstance(values, list) and values:
        return sorted({int(value) for value in values})
    return [int(item.get("track_id", 1) or 1)]


def _route_points(value: Any) -> list[list[float]]:
    if not value:
        return []
    points = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        points.append([round(float(point[0]), 3), round(float(point[1]), 3)])
    return points


def _direction_from_route(route: list[list[float]]) -> str:
    if len(route) < 2:
        return ""
    dx = route[-1][0] - route[0][0]
    dy = route[-1][1] - route[0][1]
    if abs(dx) >= abs(dy):
        return "向右" if dx >= 0 else "向左"
    return "向下" if dy >= 0 else "向上"


def _float_value(item: dict[str, Any], key: str, default: float) -> float:
    return float(item.get(key, default) or default)


def _int_value(item: dict[str, Any], key: str, default: int) -> int:
    return int(item.get(key, default) or default)
