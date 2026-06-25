import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_engine.config import EngineSettings
from backend.repository import PlateTrackRepository
import backend.main as backend_main


class BackendApiTests(unittest.TestCase):
    def test_history_records_expose_source_and_annotated_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = EngineSettings(
                project_root=root,
                detector_weights=root / "models" / "legacy" / "best.pt",
                legacy_recognizer_weights=root / "models" / "legacy" / "best_model.h5",
                recognizer_weights=root / "models" / "recognizer" / "current.pt",
                storage_root=root / "storage",
                upload_dir=root / "storage" / "uploads",
                snapshot_dir=root / "storage" / "snapshots",
                preview_dir=root / "storage" / "previews",
                annotated_video_dir=root / "storage" / "annotated_videos",
                db_path=root / "storage" / "db" / "platetrack.sqlite",
                yolo_config_dir=root / "storage" / "cache" / "ultralytics",
                mpl_config_dir=root / "storage" / "cache" / "matplotlib",
                device="cpu",
            )
            settings.prepare_runtime_dirs()
            repo = PlateTrackRepository(settings.db_path)

            old_repo = backend_main.repo
            old_settings = backend_main.settings
            backend_main.repo = repo
            backend_main.settings = settings
            try:
                video_task = repo.create_task(kind="video", source_path="", filename="camera.mp4")
                video_source = settings.upload_dir / video_task["id"] / "camera.mp4"
                video_source.parent.mkdir(parents=True, exist_ok=True)
                video_source.write_bytes(b"source-video")
                annotated = settings.annotated_video_dir / video_task["id"] / "annotated.mp4"
                annotated.parent.mkdir(parents=True, exist_ok=True)
                annotated.write_bytes(b"annotated-video")
                repo.update_source_path(video_task["id"], str(video_source))
                repo.complete_task(
                    video_task["id"],
                    {
                        "kind": "video",
                        "source_path": str(video_source),
                        "annotated_video_path": str(annotated),
                        "tracks": [
                            {
                                "track_id": 5,
                                "plate_text": "鲁A53J96",
                                "confidence": 0.90,
                                "start_time": 1.25,
                                "end_time": 2.5,
                                "start_frame": 25,
                                "end_frame": 50,
                                "observation_count": 2,
                            },
                            {
                                "track_id": 6,
                                "plate_text": "",
                                "confidence": 0.0,
                                "start_time": 3.0,
                                "end_time": 3.2,
                                "start_frame": 60,
                                "end_frame": 64,
                                "observation_count": 2,
                            }
                        ],
                    },
                )

                image_task = repo.create_task(kind="image", source_path="", filename="plate.jpg")
                image_source = settings.upload_dir / image_task["id"] / "plate.jpg"
                image_source.parent.mkdir(parents=True, exist_ok=True)
                image_source.write_bytes(b"source-image")
                image_annotated = settings.preview_dir / image_task["id"] / "annotated_frame_0.jpg"
                image_annotated.parent.mkdir(parents=True, exist_ok=True)
                image_annotated.write_bytes(b"annotated-image")
                repo.update_source_path(image_task["id"], str(image_source))
                repo.complete_task(
                    image_task["id"],
                    {
                        "kind": "image",
                        "source_path": str(image_source),
                        "annotated_image_path": str(image_annotated),
                        "tracks": [],
                    },
                )

                client = TestClient(backend_main.app)
                video_payload = client.get(f"/api/tasks/{video_task['id']}").json()
                image_payload = client.get(f"/api/tasks/{image_task['id']}").json()

                self.assertEqual(video_payload["source_media_url"], f"/api/tasks/{video_task['id']}/source")
                self.assertEqual(image_payload["source_media_url"], f"/api/tasks/{image_task['id']}/source")
                self.assertEqual(
                    image_payload["result"]["annotated_image_url"],
                    f"/api/previews/{image_task['id']}/annotated_frame_0.jpg",
                )
                self.assertEqual(video_payload["result"]["annotated_video_url"], f"/api/videos/{video_task['id']}/annotated")
                self.assertEqual(
                    video_payload["result"]["tracks"][0]["annotated_video_url"],
                    f"/api/videos/{video_task['id']}/annotated",
                )
                self.assertEqual(len(video_payload["result"]["tracks"]), 1)

                source_response = client.get(video_payload["source_media_url"])
                image_annotated_response = client.get(image_payload["result"]["annotated_image_url"])
                annotated_response = client.get(video_payload["result"]["annotated_video_url"])

                self.assertEqual(source_response.status_code, 200)
                self.assertEqual(image_annotated_response.status_code, 200)
                self.assertEqual(annotated_response.status_code, 200)
                self.assertEqual(annotated_response.headers["content-type"], "video/mp4")
            finally:
                backend_main.repo = old_repo
                backend_main.settings = old_settings

    def test_progress_events_expose_raw_and_annotated_preview_urls(self):
        event = backend_main._decorate_video_event(
            {
                "type": "progress",
                "raw_preview_path": "/tmp/previews/task-1/raw_frame_10.jpg",
                "annotated_preview_path": "/tmp/previews/task-1/annotated_frame_10.jpg",
                "preview_path": "/tmp/previews/task-1/annotated_frame_10.jpg",
            }
        )

        self.assertEqual(event["raw_preview_url"], "/api/previews/task-1/raw_frame_10.jpg")
        self.assertEqual(event["annotated_preview_url"], "/api/previews/task-1/annotated_frame_10.jpg")
        self.assertEqual(event["preview_url"], "/api/previews/task-1/annotated_frame_10.jpg")

    def test_delete_task_removes_history_record_and_media_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = EngineSettings(
                project_root=root,
                detector_weights=root / "models" / "legacy" / "best.pt",
                legacy_recognizer_weights=root / "models" / "legacy" / "best_model.h5",
                recognizer_weights=root / "models" / "recognizer" / "current.pt",
                storage_root=root / "storage",
                upload_dir=root / "storage" / "uploads",
                snapshot_dir=root / "storage" / "snapshots",
                preview_dir=root / "storage" / "previews",
                annotated_video_dir=root / "storage" / "annotated_videos",
                db_path=root / "storage" / "db" / "platetrack.sqlite",
                yolo_config_dir=root / "storage" / "cache" / "ultralytics",
                mpl_config_dir=root / "storage" / "cache" / "matplotlib",
                device="cpu",
            )
            settings.prepare_runtime_dirs()
            repo = PlateTrackRepository(settings.db_path)

            old_repo = backend_main.repo
            old_settings = backend_main.settings
            backend_main.repo = repo
            backend_main.settings = settings
            try:
                task = repo.create_task(kind="video", source_path="", filename="camera.mp4")
                media_dirs = [
                    settings.upload_dir / task["id"],
                    settings.snapshot_dir / task["id"],
                    settings.preview_dir / task["id"],
                    settings.annotated_video_dir / task["id"],
                ]
                for directory in media_dirs:
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "artifact.bin").write_bytes(b"artifact")
                repo.update_source_path(task["id"], str(media_dirs[0] / "artifact.bin"))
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
                    },
                )

                client = TestClient(backend_main.app)
                response = client.delete(f"/api/tasks/{task['id']}")

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["deleted_id"], task["id"])
                self.assertEqual(client.get(f"/api/tasks/{task['id']}").status_code, 404)
                self.assertTrue(all(not directory.exists() for directory in media_dirs))
            finally:
                backend_main.repo = old_repo
                backend_main.settings = old_settings

    def test_mount_frontend_serves_built_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            dist_dir = Path(tmp) / "dist"
            dist_dir.mkdir()
            (dist_dir / "index.html").write_text("<main>PlateTrack</main>", encoding="utf-8")

            app = FastAPI()
            backend_main.mount_frontend(app, dist_dir)

            response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("PlateTrack", response.text)


if __name__ == "__main__":
    unittest.main()
