import unittest

from ai_engine.fusion import PlateObservation, fuse_plate_observations
from ai_engine.detector import PlateDetection
from ai_engine.pipeline import PlateTrackEngine, _dedupe_detections
from ai_engine.tracking import Box, SimpleTracker


class FusionTests(unittest.TestCase):
    def test_fuses_noisy_observations_by_confidence_weighted_vote(self):
        observations = [
            PlateObservation(text="鲁A53J96", confidence=0.95, timestamp=0.0, frame_index=0),
            PlateObservation(text="鲁A53J96", confidence=0.90, timestamp=0.5, frame_index=15),
            PlateObservation(text="皖A53J96", confidence=0.30, timestamp=1.0, frame_index=30),
            PlateObservation(text="鲁A53J9G", confidence=0.40, timestamp=1.5, frame_index=45),
        ]

        fused = fuse_plate_observations(observations)

        self.assertEqual(fused.text, "鲁A53J96")
        self.assertEqual(fused.start_time, 0.0)
        self.assertEqual(fused.end_time, 1.5)
        self.assertEqual(fused.observation_count, 4)
        self.assertGreater(fused.confidence, 0.5)

    def test_prefers_eight_character_length_when_eight_char_observations_dominate(self):
        observations = [
            PlateObservation(text="粤BD12345", confidence=0.90, timestamp=0.0, frame_index=0),
            PlateObservation(text="粤BD12345", confidence=0.85, timestamp=0.5, frame_index=15),
            PlateObservation(text="粤B12345", confidence=0.70, timestamp=1.0, frame_index=30),
        ]

        fused = fuse_plate_observations(observations)

        self.assertEqual(fused.text, "粤BD12345")

    def test_preserves_timing_when_observations_have_no_readable_text(self):
        observations = [
            PlateObservation(text="", confidence=0.10, timestamp=2.0, frame_index=50, snapshot_path="first.jpg"),
            PlateObservation(text="", confidence=0.20, timestamp=3.0, frame_index=75, snapshot_path="second.jpg"),
        ]

        fused = fuse_plate_observations(observations)

        self.assertEqual(fused.text, "")
        self.assertEqual(fused.start_time, 2.0)
        self.assertEqual(fused.end_time, 3.0)
        self.assertEqual(fused.observation_count, 2)
        self.assertEqual(fused.best_snapshot_path, "second.jpg")


class TrackingTests(unittest.TestCase):
    def test_dedupe_detections_keeps_separate_plate_boxes(self):
        detections = [
            PlateDetection(Box(10, 10, 110, 50), confidence=0.90, class_id=0),
            PlateDetection(Box(14, 12, 108, 52), confidence=0.30, class_id=0),
            PlateDetection(Box(300, 20, 420, 70), confidence=0.04, class_id=0),
        ]

        kept = _dedupe_detections(detections)

        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0].box, detections[0].box)
        self.assertEqual(kept[1].box, detections[2].box)

    def test_assigns_same_track_to_overlapping_boxes_across_frames(self):
        tracker = SimpleTracker(iou_threshold=0.3, max_missed=1)

        first = tracker.update([Box(10, 10, 50, 30)], frame_index=0)
        second = tracker.update([Box(12, 11, 52, 31)], frame_index=1)
        third = tracker.update([Box(120, 80, 160, 110)], frame_index=2)

        self.assertEqual(first[0].track_id, second[0].track_id)
        self.assertNotEqual(second[0].track_id, third[0].track_id)

    def test_track_summary_includes_route_and_direction(self):
        observations = [
            PlateObservation(
                text="鲁A53J96",
                confidence=0.9,
                timestamp=1.0,
                frame_index=25,
                track_id=3,
                bbox=(10.0, 20.0, 50.0, 40.0),
                center=(30.0, 30.0),
            ),
            PlateObservation(
                text="鲁A53J96",
                confidence=0.95,
                timestamp=2.0,
                frame_index=50,
                track_id=3,
                bbox=(30.0, 20.0, 70.0, 40.0),
                center=(50.0, 30.0),
            ),
        ]

        tracks = PlateTrackEngine._tracks_from_observations(observations)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["track_id"], 3)
        self.assertEqual(tracks[0]["route"], [[30.0, 30.0], [50.0, 30.0]])
        self.assertEqual(tracks[0]["direction"], "向右")
        self.assertEqual(tracks[0]["start_frame"], 25)
        self.assertEqual(tracks[0]["end_frame"], 50)

    def test_same_plate_tracks_become_one_vehicle_record(self):
        observations = [
            PlateObservation(
                text="鲁A53J96",
                confidence=0.72,
                timestamp=2.0,
                frame_index=50,
                track_id=9,
                snapshot_path="track_9_frame_50.jpg",
                center=(70.0, 30.0),
            ),
            PlateObservation(
                text="鲁A53J96",
                confidence=0.94,
                timestamp=1.0,
                frame_index=25,
                track_id=3,
                snapshot_path="track_3_frame_25.jpg",
                center=(30.0, 30.0),
            ),
            PlateObservation(
                text="鲁A53J96",
                confidence=0.80,
                timestamp=3.0,
                frame_index=75,
                track_id=9,
                snapshot_path="track_9_frame_75.jpg",
                center=(90.0, 30.0),
            ),
        ]

        tracks = PlateTrackEngine._tracks_from_observations(observations)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["track_id"], 3)
        self.assertEqual(tracks[0]["source_track_ids"], [3, 9])
        self.assertEqual(tracks[0]["plate_text"], "鲁A53J96")
        self.assertEqual(tracks[0]["start_time"], 1.0)
        self.assertEqual(tracks[0]["end_time"], 3.0)
        self.assertEqual(tracks[0]["start_frame"], 25)
        self.assertEqual(tracks[0]["end_frame"], 75)
        self.assertEqual(tracks[0]["observation_count"], 3)
        self.assertEqual(tracks[0]["best_snapshot_path"], "track_3_frame_25.jpg")
        self.assertEqual(tracks[0]["route"], [[30.0, 30.0], [70.0, 30.0], [90.0, 30.0]])

    def test_unread_tracks_do_not_become_vehicle_records(self):
        observations = [
            PlateObservation(text="", confidence=0.1, timestamp=1.0, frame_index=25, track_id=1),
            PlateObservation(text="", confidence=0.2, timestamp=2.0, frame_index=50, track_id=2),
        ]

        tracks = PlateTrackEngine._tracks_from_observations(observations)

        self.assertEqual(tracks, [])


if __name__ == "__main__":
    unittest.main()
