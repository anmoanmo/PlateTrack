import tempfile
import unittest
from pathlib import Path

from backend.repository import PlateTrackRepository


class RepositoryTests(unittest.TestCase):
    def test_stores_completed_video_task_and_searches_tracks(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = PlateTrackRepository(Path(tmp) / "platetrack.sqlite")
            task = repo.create_task(kind="video", source_path="/tmp/demo.mp4", filename="demo.mp4")
            repo.complete_task(
                task["id"],
                {
                    "tracks": [
                        {
                            "track_id": 1,
                            "plate_text": "鲁A53J96",
                            "confidence": 0.88,
                            "start_time": 1.0,
                            "end_time": 4.5,
                            "observation_count": 3,
                            "best_snapshot_path": "storage/snapshots/task_1/track_1.jpg",
                        }
                    ],
                    "summary": {"track_count": 1},
                },
            )

            tasks = repo.list_tasks()
            results = repo.search_tracks(plate_query="鲁A", start_time=0.0, end_time=5.0)

        self.assertEqual(tasks[0]["status"], "completed")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["plate_text"], "鲁A53J96")
        self.assertEqual(results[0]["task_filename"], "demo.mp4")
        self.assertEqual(results[0]["track_id"], 1)

    def test_materializes_tracks_and_observations_for_vehicle_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = PlateTrackRepository(Path(tmp) / "platetrack.sqlite")
            task = repo.create_task(kind="video", source_path="/tmp/camera.avi", filename="camera.avi")
            repo.complete_task(
                task["id"],
                {
                    "tracks": [
                        {
                            "track_id": 7,
                            "plate_text": "粤BD12345",
                            "confidence": 0.91,
                            "start_time": 2.0,
                            "end_time": 3.0,
                            "observation_count": 2,
                            "best_snapshot_path": "storage/snapshots/task_1/track_7.jpg",
                        }
                    ],
                    "observations": [
                        {
                            "track_id": 7,
                            "text": "粤BD12345",
                            "confidence": 0.87,
                            "timestamp": 2.0,
                            "frame_index": 50,
                            "bbox": [10.0, 20.0, 50.0, 40.0],
                            "center": [30.0, 30.0],
                            "snapshot_path": "storage/snapshots/task_1/track_7_frame_50.jpg",
                        },
                        {
                            "track_id": 7,
                            "text": "粤BD12345",
                            "confidence": 0.91,
                            "timestamp": 3.0,
                            "frame_index": 75,
                            "bbox": [20.0, 20.0, 60.0, 40.0],
                            "center": [40.0, 30.0],
                            "snapshot_path": "storage/snapshots/task_1/track_7_frame_75.jpg",
                        },
                    ],
                    "summary": {"track_count": 1},
                },
            )

            tracks = repo.search_tracks(plate_query="粤BD", start_time=0.0, end_time=5.0)
            observations = repo.list_observations(task_id=task["id"], track_id=7)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["track_id"], 7)
        self.assertEqual(tracks[0]["route"], [[30.0, 30.0], [40.0, 30.0]])
        self.assertEqual(tracks[0]["direction"], "向右")
        self.assertEqual(len(observations), 2)
        self.assertEqual(observations[0]["frame_index"], 50)
        self.assertEqual(observations[1]["center"], [40.0, 30.0])

    def test_search_merges_same_plate_tracks_within_one_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = PlateTrackRepository(Path(tmp) / "platetrack.sqlite")
            task = repo.create_task(kind="video", source_path="/tmp/camera.avi", filename="camera.avi")
            repo.complete_task(
                task["id"],
                {
                    "tracks": [
                        {
                            "track_id": 9,
                            "plate_text": "鲁A53J96",
                            "confidence": 0.72,
                            "start_time": 2.0,
                            "end_time": 3.0,
                            "start_frame": 50,
                            "end_frame": 75,
                            "observation_count": 2,
                            "best_snapshot_path": "storage/snapshots/task_1/track_9_frame_50.jpg",
                            "route": [[70.0, 30.0], [90.0, 30.0]],
                        },
                        {
                            "track_id": 3,
                            "plate_text": "鲁A53J96",
                            "confidence": 0.94,
                            "start_time": 1.0,
                            "end_time": 1.0,
                            "start_frame": 25,
                            "end_frame": 25,
                            "observation_count": 1,
                            "best_snapshot_path": "storage/snapshots/task_1/track_3_frame_25.jpg",
                            "route": [[30.0, 30.0]],
                        },
                    ],
                    "summary": {"track_count": 2},
                },
            )

            results = repo.search_tracks(plate_query="鲁A", start_time=0.0, end_time=5.0)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["track_id"], 3)
        self.assertEqual(results[0]["source_track_ids"], [3, 9])
        self.assertEqual(results[0]["plate_text"], "鲁A53J96")
        self.assertEqual(results[0]["start_time"], 1.0)
        self.assertEqual(results[0]["end_time"], 3.0)
        self.assertEqual(results[0]["start_frame"], 25)
        self.assertEqual(results[0]["end_frame"], 75)
        self.assertEqual(results[0]["observation_count"], 3)
        self.assertEqual(results[0]["best_snapshot_path"], "storage/snapshots/task_1/track_3_frame_25.jpg")
        self.assertEqual(results[0]["route"], [[30.0, 30.0], [70.0, 30.0], [90.0, 30.0]])

    def test_search_hides_invalid_vehicle_records_but_keeps_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = PlateTrackRepository(Path(tmp) / "platetrack.sqlite")
            task = repo.create_task(kind="video", source_path="/tmp/camera.avi", filename="camera.avi")
            repo.complete_task(
                task["id"],
                {
                    "tracks": [
                        {
                            "track_id": 1,
                            "plate_text": "鲁A53J96",
                            "confidence": 0.90,
                            "start_time": 1.0,
                            "end_time": 2.0,
                            "observation_count": 3,
                        },
                        {
                            "track_id": 2,
                            "plate_text": "",
                            "confidence": 0.0,
                            "start_time": 3.0,
                            "end_time": 3.2,
                            "observation_count": 2,
                        },
                        {
                            "track_id": 3,
                            "plate_text": "京士之星",
                            "confidence": 0.99,
                            "start_time": 4.0,
                            "end_time": 4.5,
                            "observation_count": 4,
                        },
                    ],
                    "observations": [
                        {"track_id": 2, "text": "", "confidence": 0.0, "timestamp": 3.0, "frame_index": 75},
                        {"track_id": 3, "text": "京士之星", "confidence": 0.99, "timestamp": 4.0, "frame_index": 100},
                    ],
                },
            )

            results = repo.search_tracks()
            observations = repo.list_observations(task_id=task["id"])

        self.assertEqual([track["plate_text"] for track in results], ["鲁A53J96"])
        self.assertEqual(len(observations), 2)

    def test_delete_task_removes_task_tracks_and_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = PlateTrackRepository(Path(tmp) / "platetrack.sqlite")
            task = repo.create_task(kind="video", source_path="/tmp/camera.avi", filename="camera.avi")
            repo.complete_task(
                task["id"],
                {
                    "kind": "video",
                    "tracks": [
                        {
                            "track_id": 1,
                            "plate_text": "鲁A53J96",
                            "confidence": 0.90,
                            "start_time": 1.0,
                            "end_time": 2.0,
                            "observation_count": 2,
                        }
                    ],
                    "observations": [
                        {"track_id": 1, "text": "鲁A53J96", "confidence": 0.90, "timestamp": 1.0, "frame_index": 25}
                    ],
                },
            )

            deleted = repo.delete_task(task["id"])

            with self.assertRaises(KeyError):
                repo.get_task(task["id"])
            self.assertEqual(deleted["id"], task["id"])
            self.assertEqual(repo.search_tracks(), [])
            self.assertEqual(repo.list_observations(task_id=task["id"]), [])


if __name__ == "__main__":
    unittest.main()
