from __future__ import annotations

import cv2
import numpy as np

from ai_engine.tracking import Box


PLATE_TARGET_WIDTH = 240
PLATE_TARGET_HEIGHT = 80


def is_plate_like_image(
    image: np.ndarray,
    min_aspect: float = 2.0,
    max_aspect: float = 6.0,
    min_side: int = 24,
    max_height: int = 512,
    max_width: int = 1600,
) -> bool:
    if image is None or image.size == 0:
        return False
    height, width = image.shape[:2]
    if height < min_side or width < min_side:
        return False
    if height > max_height or width > max_width:
        return False
    aspect = width / max(height, 1)
    return min_aspect <= aspect <= max_aspect


def _clip_box(box: Box | tuple[float, float, float, float], image_shape) -> tuple[int, int, int, int]:
    if isinstance(box, Box):
        values = box.as_tuple()
    else:
        values = box
    height, width = image_shape[:2]
    x1, y1, x2, y2 = values
    x1 = int(max(0, min(width - 1, round(x1))))
    y1 = int(max(0, min(height - 1, round(y1))))
    x2 = int(max(0, min(width, round(x2))))
    y2 = int(max(0, min(height, round(y2))))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return x1, y1, x2, y2


def _corners_from_box(box: Box) -> np.ndarray:
    return np.array(
        [[box.x1, box.y1], [box.x2, box.y1], [box.x2, box.y2], [box.x1, box.y2]],
        dtype="float32",
    )


def _box_from_corners(corners: np.ndarray) -> tuple[float, float, float, float]:
    corners = np.asarray(corners, dtype="float32")
    return (
        float(np.min(corners[:, 0])),
        float(np.min(corners[:, 1])),
        float(np.max(corners[:, 0])),
        float(np.max(corners[:, 1])),
    )


def _expanded_box(corners: np.ndarray, image_shape, pad_ratio: float = 0.20, min_pad: int = 4):
    x1, y1, x2, y2 = _box_from_corners(corners)
    width = x2 - x1
    height = y2 - y1
    return _clip_box(
        (
            x1 - max(min_pad, width * pad_ratio),
            y1 - max(min_pad, height * pad_ratio),
            x2 + max(min_pad, width * pad_ratio),
            y2 + max(min_pad, height * pad_ratio),
        ),
        image_shape,
    )


def order_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def _quad_area(points: np.ndarray) -> float:
    return float(abs(cv2.contourArea(np.asarray(points, dtype="float32").reshape(-1, 1, 2))))


def _is_reasonable_plate_quad(points: np.ndarray, image_shape) -> bool:
    pts = np.asarray(points, dtype="float32")
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False
    height, width = image_shape[:2]
    if np.any(pts[:, 0] < -2) or np.any(pts[:, 0] > width + 2):
        return False
    if np.any(pts[:, 1] < -2) or np.any(pts[:, 1] > height + 2):
        return False
    rect = order_points(pts)
    top_width = np.linalg.norm(rect[1] - rect[0])
    bottom_width = np.linalg.norm(rect[2] - rect[3])
    left_height = np.linalg.norm(rect[3] - rect[0])
    right_height = np.linalg.norm(rect[2] - rect[1])
    avg_width = (top_width + bottom_width) / 2.0
    avg_height = (left_height + right_height) / 2.0
    aspect = avg_width / max(avg_height, 1e-6)
    return avg_width >= 8 and avg_height >= 4 and 1.6 <= aspect <= 7.5 and _quad_area(rect) >= 40


def _rect_quad_from_contour(contour, offset: tuple[int, int]):
    rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), _ = rect
    if rw <= 1 or rh <= 1:
        return None
    aspect = max(rw, rh) / max(min(rw, rh), 1e-6)
    if aspect < 1.6:
        return None
    points = cv2.boxPoints(rect).astype("float32")
    points[:, 0] += offset[0]
    points[:, 1] += offset[1]
    return order_points(points)


def _find_color_plate_quads(image: np.ndarray, box: tuple[int, int, int, int]) -> list[np.ndarray]:
    x1, y1, x2, y2 = box
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([90, 45, 35]), np.array([140, 255, 255]))
    green = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([90, 255, 255]))
    yellow = cv2.inRange(hsv, np.array([15, 35, 35]), np.array([40, 255, 255]))
    mask = cv2.bitwise_or(cv2.bitwise_or(blue, green), yellow)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(80, roi.shape[0] * roi.shape[1] * 0.05)
    quads = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            continue
        quad = _rect_quad_from_contour(contour, (x1, y1))
        if quad is not None and _is_reasonable_plate_quad(quad, image.shape):
            quads.append(quad)
    return quads


def _find_edge_plate_quads(image: np.ndarray, box: tuple[int, int, int, int]) -> list[np.ndarray]:
    x1, y1, x2, y2 = box
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 160)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(80, roi.shape[0] * roi.shape[1] * 0.04)
    quads = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            continue
        quad = _rect_quad_from_contour(contour, (x1, y1))
        if quad is not None and _is_reasonable_plate_quad(quad, image.shape):
            quads.append(quad)
    return quads


def refine_corners_with_contours(image: np.ndarray, initial_corners: np.ndarray) -> np.ndarray:
    search_box = _expanded_box(initial_corners, image.shape)
    for quad in _find_color_plate_quads(image, search_box) + _find_edge_plate_quads(image, search_box):
        return order_points(quad).astype("float32")
    return order_points(initial_corners).astype("float32")


def four_point_transform(
    image: np.ndarray,
    points: np.ndarray,
    target_width: int = PLATE_TARGET_WIDTH,
    target_height: int = PLATE_TARGET_HEIGHT,
) -> np.ndarray:
    rect = order_points(points)
    dst = np.array(
        [[0, 0], [target_width - 1, 0], [target_width - 1, target_height - 1], [0, target_height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _crop_candidate(image: np.ndarray, box, target_width: int = PLATE_TARGET_WIDTH, target_height: int = PLATE_TARGET_HEIGHT):
    x1, y1, x2, y2 = _clip_box(box, image.shape)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def _add_unique(candidates: list[np.ndarray], candidate):
    if candidate is None or candidate.size == 0:
        return
    if candidate.shape[:2] != (PLATE_TARGET_HEIGHT, PLATE_TARGET_WIDTH):
        candidate = cv2.resize(candidate, (PLATE_TARGET_WIDTH, PLATE_TARGET_HEIGHT))
    for existing in candidates:
        if existing.shape == candidate.shape and float(np.mean(cv2.absdiff(existing, candidate))) < 1.0:
            return
    candidates.append(candidate)


def build_plate_candidates(image: np.ndarray, box: Box) -> list[np.ndarray]:
    initial_corners = _corners_from_box(box)
    refined = refine_corners_with_contours(image, initial_corners)
    candidates: list[np.ndarray] = []
    for corners in (refined, order_points(initial_corners)):
        if _is_reasonable_plate_quad(corners, image.shape):
            try:
                _add_unique(candidates, four_point_transform(image, corners))
            except cv2.error:
                pass
    _add_unique(candidates, _crop_candidate(image, _expanded_box(initial_corners, image.shape)))
    _add_unique(candidates, _crop_candidate(image, _box_from_corners(initial_corners)))
    if not candidates:
        _add_unique(candidates, cv2.resize(image, (PLATE_TARGET_WIDTH, PLATE_TARGET_HEIGHT)))
    return candidates
