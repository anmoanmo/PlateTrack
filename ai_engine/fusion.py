from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re


PLATE_TEXT_CLEANUP = re.compile(r"[\s·.-]+")


@dataclass(frozen=True)
class PlateObservation:
    text: str
    confidence: float
    timestamp: float
    frame_index: int
    track_id: int | None = None
    min_confidence: float | None = None
    raw_text: str | None = None
    snapshot_path: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    center: tuple[float, float] | None = None


@dataclass(frozen=True)
class FusedPlate:
    text: str
    confidence: float
    start_time: float
    end_time: float
    observation_count: int
    best_snapshot_path: str | None
    best_observation: PlateObservation | None


def normalize_plate_text(text: str) -> str:
    return PLATE_TEXT_CLEANUP.sub("", text or "").upper()


def _select_length(observations: list[PlateObservation]) -> int:
    length_scores: Counter[int] = Counter()
    for observation in observations:
        text = normalize_plate_text(observation.text)
        if text:
            length_scores[len(text)] += max(float(observation.confidence), 0.01)
    if not length_scores:
        return 0
    return length_scores.most_common(1)[0][0]


def fuse_plate_observations(observations: list[PlateObservation]) -> FusedPlate:
    usable = [item for item in observations if normalize_plate_text(item.text)]
    if not usable:
        if observations:
            best_observation = max(observations, key=lambda item: float(item.confidence))
            return FusedPlate(
                text="",
                confidence=0.0,
                start_time=float(min(item.timestamp for item in observations)),
                end_time=float(max(item.timestamp for item in observations)),
                observation_count=len(observations),
                best_snapshot_path=best_observation.snapshot_path,
                best_observation=best_observation,
            )
        return FusedPlate(
            text="",
            confidence=0.0,
            start_time=0.0,
            end_time=0.0,
            observation_count=0,
            best_snapshot_path=None,
            best_observation=None,
        )

    target_length = _select_length(usable)
    same_length = [
        observation
        for observation in usable
        if len(normalize_plate_text(observation.text)) == target_length
    ]
    if not same_length:
        same_length = usable

    votes: list[defaultdict[str, float]] = [defaultdict(float) for _ in range(target_length)]
    total_weights = [0.0 for _ in range(target_length)]
    for observation in same_length:
        text = normalize_plate_text(observation.text)
        weight = max(float(observation.confidence), 0.01)
        for index, char in enumerate(text[:target_length]):
            votes[index][char] += weight
            total_weights[index] += weight

    fused_chars = []
    char_confidences = []
    for index, position_votes in enumerate(votes):
        if not position_votes:
            continue
        char, score = max(position_votes.items(), key=lambda item: item[1])
        fused_chars.append(char)
        char_confidences.append(score / max(total_weights[index], 1e-9))

    best_observation = max(
        usable,
        key=lambda item: (
            float(item.confidence),
            float(item.min_confidence if item.min_confidence is not None else item.confidence),
        ),
    )
    mean_observation_confidence = sum(max(float(item.confidence), 0.0) for item in same_length) / max(len(same_length), 1)
    vote_confidence = float(sum(char_confidences) / max(len(char_confidences), 1))
    return FusedPlate(
        text="".join(fused_chars),
        confidence=vote_confidence * mean_observation_confidence,
        start_time=float(min(item.timestamp for item in usable)),
        end_time=float(max(item.timestamp for item in usable)),
        observation_count=len(usable),
        best_snapshot_path=best_observation.snapshot_path,
        best_observation=best_observation,
    )
