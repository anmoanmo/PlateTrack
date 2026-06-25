from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote
import json
import queue
import shutil
import threading

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ai_engine.config import EngineSettings
from ai_engine.pipeline import PlateTrackEngine
from ai_engine.records import filter_searchable_vehicle_records, merge_vehicle_records
from backend.repository import PlateTrackRepository


settings = EngineSettings.from_env()
settings.prepare_runtime_dirs()
repo = PlateTrackRepository(settings.db_path)
engine = PlateTrackEngine(settings)
video_job_queues: dict[str, queue.Queue[dict[str, Any]]] = {}

app = FastAPI(title="PlateTrack 接口服务", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "detector_weights": str(settings.detector_weights),
        "detector_weights_exists": settings.detector_weights.exists(),
        "compat_recognizer_weights": str(settings.legacy_recognizer_weights),
        "compat_recognizer_weights_exists": settings.legacy_recognizer_weights.exists(),
        "recognizer_weights": str(settings.recognizer_weights),
        "recognizer_weights_exists": settings.recognizer_weights.exists(),
        "recognizer": engine.recognizer_name,
        "db_path": str(settings.db_path),
    }


@app.post("/api/images/recognize")
def recognize_image(file: UploadFile = File(...)) -> dict[str, Any]:
    task = repo.create_task(kind="image", source_path="", filename=file.filename or "image")
    try:
        upload_path = _save_upload(file, settings.upload_dir / task["id"])
        task = _update_source_path(task["id"], upload_path)
        result = engine.recognize_image(upload_path, task_id=task["id"])
        completed = repo.complete_task(task["id"], _decorate_result(result, task=task))
        return _decorate_task(completed)
    except Exception as exc:
        failed = repo.fail_task(task["id"], str(exc))
        raise HTTPException(status_code=500, detail=_decorate_task(failed)) from exc


@app.post("/api/videos/analyze")
def analyze_video(
    file: UploadFile = File(...),
    sample_fps: float = Form(2.0),
    max_frames: int = Form(240),
) -> dict[str, Any]:
    task = repo.create_task(kind="video", source_path="", filename=file.filename or "video")
    try:
        upload_path = _save_upload(file, settings.upload_dir / task["id"])
        task = _update_source_path(task["id"], upload_path)
        result = engine.analyze_video(upload_path, task_id=task["id"], sample_fps=sample_fps, max_frames=max_frames)
        completed = repo.complete_task(task["id"], _decorate_result(result, task=task))
        return _decorate_task(completed)
    except Exception as exc:
        failed = repo.fail_task(task["id"], str(exc))
        raise HTTPException(status_code=500, detail=_decorate_task(failed)) from exc


@app.post("/api/videos/jobs")
def create_video_job(
    file: UploadFile = File(...),
    sample_fps: float = Form(2.0),
    max_frames: int = Form(240),
) -> dict[str, Any]:
    task = repo.create_task(kind="video", source_path="", filename=file.filename or "video")
    try:
        upload_path = _save_upload(file, settings.upload_dir / task["id"])
        task = _update_source_path(task["id"], upload_path)
    except Exception as exc:
        failed = repo.fail_task(task["id"], str(exc))
        raise HTTPException(status_code=500, detail=_decorate_task(failed)) from exc

    events: queue.Queue[dict[str, Any]] = queue.Queue()
    video_job_queues[task["id"]] = events
    thread = threading.Thread(
        target=_run_video_job,
        args=(task["id"], upload_path, sample_fps, max_frames, events),
        daemon=True,
    )
    thread.start()
    decorated = _decorate_task(task)
    decorated["events_url"] = f"/api/videos/jobs/{task['id']}/events"
    return decorated


@app.get("/api/videos/jobs/{task_id}/events")
def stream_video_job(task_id: str) -> StreamingResponse:
    events = video_job_queues.get(task_id)
    if events is None:
        try:
            task = _decorate_task(repo.get_task(task_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return StreamingResponse(_single_task_event(task), media_type="text/event-stream")
    return StreamingResponse(_stream_events(events), media_type="text/event-stream")


@app.get("/api/tasks")
def list_tasks(limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    return {"items": [_decorate_task(task) for task in repo.list_tasks(limit=limit)]}


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    try:
        return _decorate_task(repo.get_task(task_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str) -> dict[str, Any]:
    try:
        task = repo.get_task(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if task["status"] == "pending":
        raise HTTPException(status_code=409, detail="任务仍在处理中，暂不能删除")
    deleted = repo.delete_task(task_id)
    _delete_task_media(task_id)
    video_job_queues.pop(task_id, None)
    return {"deleted_id": deleted["id"]}


@app.get("/api/tasks/{task_id}/source")
def task_source_media(task_id: str) -> FileResponse:
    try:
        task = repo.get_task(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    path = Path(str(task.get("source_path", ""))).resolve()
    root = settings.upload_dir.resolve()
    if root not in path.parents or not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="未找到历史源文件")
    return FileResponse(path)


@app.get("/api/search")
def search_tracks(
    plate_query: str = "",
    start_time: float | None = None,
    end_time: float | None = None,
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    tracks = repo.search_tracks(plate_query=plate_query, start_time=start_time, end_time=end_time, limit=limit)
    return {"items": [_decorate_track(track) for track in tracks]}


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    return repo.stats()


@app.get("/api/snapshots/{task_id}/{filename}")
def snapshot(task_id: str, filename: str) -> FileResponse:
    path = (settings.snapshot_dir / task_id / filename).resolve()
    root = settings.snapshot_dir.resolve()
    if root not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="未找到截图")
    return FileResponse(path)


@app.get("/api/previews/{task_id}/{filename}")
def preview_frame(task_id: str, filename: str) -> FileResponse:
    path = (settings.preview_dir / task_id / filename).resolve()
    root = settings.preview_dir.resolve()
    if root not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="未找到预览帧")
    return FileResponse(path)


@app.get("/api/videos/{task_id}/annotated")
def annotated_video(task_id: str) -> FileResponse:
    root = settings.annotated_video_dir.resolve()
    directory = (settings.annotated_video_dir / task_id).resolve()
    if root not in directory.parents or not directory.exists():
        raise HTTPException(status_code=404, detail="未找到带框视频")
    browser_path = directory / "annotated_browser.mp4"
    if browser_path.exists():
        return FileResponse(browser_path)
    for filename in ("annotated.mp4", "annotated.avi"):
        path = directory / filename
        if path.exists():
            if PlateTrackEngine._transcode_to_browser_mp4(path, browser_path):
                return FileResponse(browser_path)
            return FileResponse(path)
    raise HTTPException(status_code=404, detail="未找到带框视频")


def _save_upload(file: UploadFile, directory: Path) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    filename = Path(file.filename or "upload").name
    output_path = directory / filename
    with output_path.open("wb") as output:
        shutil.copyfileobj(file.file, output)
    return str(output_path)


def _update_source_path(task_id: str, source_path: str) -> dict[str, Any]:
    return repo.update_source_path(task_id, source_path)


def _decorate_task(task: dict[str, Any]) -> dict[str, Any]:
    task = dict(task)
    if _source_media_exists(task):
        task["source_media_url"] = f"/api/tasks/{quote(task['id'])}/source"
    task["result"] = _decorate_result(task.get("result", {}), task=task)
    return task


def _decorate_result(result: dict[str, Any], task: dict[str, Any] | None = None) -> dict[str, Any]:
    result = dict(result or {})
    annotated_video_url = _annotated_video_url(result, task)
    task_kind = str(task.get("kind", "") if task is not None else result.get("kind", "") or "")
    result["tracks"] = [
        _decorate_track(track, task=task, annotated_video_url=annotated_video_url)
        for track in filter_searchable_vehicle_records(
            merge_vehicle_records([dict(item) for item in result.get("tracks", [])]),
            task_kind=task_kind,
        )
    ]
    annotated_path = result.get("annotated_video_path") or result.get("summary", {}).get("annotated_video_path")
    if annotated_path:
        path = Path(annotated_path)
        result["annotated_video_url"] = f"/api/videos/{quote(path.parent.name)}/annotated"
    elif annotated_video_url:
        result["annotated_video_url"] = annotated_video_url
    annotated_image_path = result.get("annotated_image_path") or result.get("summary", {}).get("annotated_image_path")
    if annotated_image_path:
        path = Path(annotated_image_path)
        result["annotated_image_url"] = f"/api/previews/{quote(path.parent.name)}/{quote(path.name)}"
    if "summary" in result and isinstance(result["summary"], dict):
        result["summary"] = dict(result["summary"])
        result["summary"]["track_count"] = len(result["tracks"])
    return result


def _decorate_track(
    track: dict[str, Any],
    *,
    task: dict[str, Any] | None = None,
    annotated_video_url: str = "",
) -> dict[str, Any]:
    item = dict(track)
    if task is not None:
        item.setdefault("task_id", task.get("id"))
        item.setdefault("task_kind", task.get("kind"))
        item.setdefault("task_filename", task.get("filename"))
    snapshot_path = item.get("best_snapshot_path")
    if snapshot_path:
        path = Path(snapshot_path)
        item["snapshot_url"] = f"/api/snapshots/{quote(path.parent.name)}/{quote(path.name)}"
    if not annotated_video_url and item.get("task_kind") == "video" and item.get("task_id"):
        annotated_video_url = f"/api/videos/{quote(str(item['task_id']))}/annotated"
    if annotated_video_url:
        item["annotated_video_url"] = annotated_video_url
    return item


def _run_video_job(
    task_id: str,
    upload_path: str,
    sample_fps: float,
    max_frames: int,
    events: queue.Queue[dict[str, Any]],
) -> None:
    def emit(event: dict[str, Any]) -> None:
        events.put(_decorate_video_event(event))

    try:
        result = engine.analyze_video(
            upload_path,
            task_id=task_id,
            sample_fps=sample_fps,
            max_frames=max_frames,
            event_callback=emit,
        )
        completed = repo.complete_task(task_id, _decorate_result(result, task=repo.get_task(task_id)))
        events.put({"type": "completed", "task": _decorate_task(completed)})
    except Exception as exc:
        failed = repo.fail_task(task_id, str(exc))
        events.put({"type": "failed", "error": str(exc), "task": _decorate_task(failed)})
    finally:
        events.put({"type": "done"})


def _decorate_video_event(event: dict[str, Any]) -> dict[str, Any]:
    item = dict(event)
    raw_preview_path = item.get("raw_preview_path")
    if raw_preview_path:
        path = Path(raw_preview_path)
        item["raw_preview_url"] = f"/api/previews/{quote(path.parent.name)}/{quote(path.name)}"
    annotated_preview_path = item.get("annotated_preview_path")
    if annotated_preview_path:
        path = Path(annotated_preview_path)
        item["annotated_preview_url"] = f"/api/previews/{quote(path.parent.name)}/{quote(path.name)}"
    preview_path = item.get("preview_path")
    if preview_path:
        path = Path(preview_path)
        item["preview_url"] = f"/api/previews/{quote(path.parent.name)}/{quote(path.name)}"
    item["tracks"] = [_decorate_track(track) for track in item.get("tracks", [])]
    return item


def _source_media_exists(task: dict[str, Any]) -> bool:
    source_path = str(task.get("source_path", "") or "")
    if not source_path:
        return False
    path = Path(source_path).resolve()
    root = settings.upload_dir.resolve()
    return root in path.parents and path.exists() and path.is_file()


def _delete_task_media(task_id: str) -> None:
    for root in [settings.upload_dir, settings.snapshot_dir, settings.preview_dir, settings.annotated_video_dir]:
        _delete_task_directory(root, task_id)


def _delete_task_directory(root: Path, task_id: str) -> None:
    root_path = root.resolve()
    path = (root / task_id).resolve()
    if path == root_path or root_path not in path.parents:
        return
    if path.exists():
        shutil.rmtree(path)


def _annotated_video_url(result: dict[str, Any], task: dict[str, Any] | None) -> str:
    annotated_path = result.get("annotated_video_path") or result.get("summary", {}).get("annotated_video_path")
    if annotated_path:
        return f"/api/videos/{quote(Path(annotated_path).parent.name)}/annotated"
    if task is None or task.get("kind") != "video":
        return ""
    task_id = str(task.get("id", ""))
    if not task_id:
        return ""
    directory = settings.annotated_video_dir / task_id
    if (directory / "annotated.mp4").exists() or (directory / "annotated.avi").exists():
        return f"/api/videos/{quote(task_id)}/annotated"
    return ""


def _stream_events(events: queue.Queue[dict[str, Any]]):
    while True:
        try:
            event = events.get(timeout=15)
        except queue.Empty:
            yield ": heartbeat\n\n"
            continue
        if event.get("type") == "done":
            break
        yield _sse(event)


def _single_task_event(task: dict[str, Any]):
    event_type = "completed" if task["status"] == "completed" else "failed" if task["status"] == "failed" else "pending"
    yield _sse({"type": event_type, "task": task})


def _sse(event: dict[str, Any]) -> str:
    event_type = str(event.get("type", "message"))
    payload = json.dumps(event, ensure_ascii=False)
    return f"event: {event_type}\ndata: {payload}\n\n"


def mount_frontend(target_app: FastAPI, dist_dir: str | Path | None = None) -> None:
    directory = Path(dist_dir) if dist_dir is not None else settings.project_root / "frontend" / "dist"
    if not (directory / "index.html").exists():
        return
    target_app.mount("/", StaticFiles(directory=directory, html=True), name="frontend")


mount_frontend(app)
