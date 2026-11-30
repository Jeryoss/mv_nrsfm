"""Loopback-only workbench with local uploads and bounded inference jobs."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..checkpoints import data_home, studio_models
from .export import export_result
from .inference import JobManager
from .storage import SessionStore, normalize_video
from .runtime import runtime_info


class InferenceOptions(BaseModel):
    mode: Literal["single", "multiview"] = "single"
    model: str = Field(min_length=1, max_length=100)
    device: Literal["cpu", "cuda"] = "cpu"
    source: Literal["keypoints", "rgb"] = "keypoints"
    views: list[int] = Field(min_length=1, max_length=6)
    offsets: list[float] | None = None
    fps: float = Field(default=15, gt=0, le=60)
    start: float = Field(default=0, ge=0)
    end: float | None = Field(default=None, ge=0)
    max_frames: int = Field(default=600, ge=1, le=6000)
    confidence: float = Field(default=0.1, ge=0, le=1)
    smooth: bool = True
    optimize: bool = False
    fit_epochs: int = Field(default=100, ge=1, le=500)
    fit_learning_rate: float = Field(default=5e-4, ge=1e-6, le=0.01)


def create_app(home=None):
    import os
    import torch

    torch.set_num_threads(int(os.environ.get("NRSFM_TORCH_THREADS", "1")))
    store = SessionStore(home or data_home())
    os.environ.setdefault("XDG_CACHE_HOME", str(store.home / "cache"))
    manager = JobManager(store)
    static = Path(__file__).parent / "static"
    app = FastAPI(title="NRSfM Studio", version="0.2.0.dev0")
    app.state.store, app.state.manager = store, manager

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            parsed = urlsplit(origin)
            if parsed.hostname not in {"localhost", "127.0.0.1", "::1", "testserver"}:
                return JSONResponse(
                    {"detail": "Only local browser origins are allowed"},
                    status_code=403,
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(ValueError)
    async def value_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": app.version,
            **runtime_info(),
        }

    @app.get("/api/config")
    def config():
        return {
            "models": studio_models(store.home),
            "samples": store.samples(),
            **runtime_info(),
        }

    @app.post("/api/samples/{sample_id}")
    def open_sample(sample_id: str):
        return store.open_sample(sample_id)

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str):
        return store.get(session_id)

    @app.post("/api/sessions/upload")
    async def upload(files: list[UploadFile] = File(...)):
        if not 1 <= len(files) <= 9:
            raise ValueError("select up to eight videos and one keypoint archive")
        meta = store.create(Path(files[0].filename or "Recording").stem)
        directory = store.directory(meta["id"])
        total, archive_path = 0, None
        try:
            for file in files:
                suffix = Path(file.filename or "").suffix.lower()
                if suffix not in {".mp4", ".mov", ".avi", ".webm", ".mkv", ".npz"}:
                    raise ValueError("supported files: MP4, MOV, AVI, WebM, MKV, NPZ")
                if suffix == ".npz" and archive_path is not None:
                    raise ValueError("only one keypoint archive is supported")
                filename = (
                    "keypoints.npz"
                    if suffix == ".npz"
                    else f"upload_{len(meta['views'])}{suffix}"
                )
                path = directory / filename
                with path.open("wb") as handle:
                    while block := await file.read(1024 * 1024):
                        total += len(block)
                        if total > 1024 * 1024 * 1024:
                            raise ValueError("session upload exceeds 1 GiB")
                        handle.write(block)
                if suffix == ".npz":
                    archive_path = path
                else:
                    if len(meta["views"]) >= 8:
                        raise ValueError("at most eight camera views are supported")
                    index = len(meta["views"])
                    filename = f"view_{index}.mp4"
                    info = await run_in_threadpool(
                        normalize_video, path, directory / filename
                    )
                    path.unlink()
                    meta["views"].append(
                        {
                            "id": str(index),
                            "name": f"View {index + 1:02d}",
                            "file": filename,
                            "kind": "video",
                            "offset": 0.0,
                            **info,
                        }
                    )
            if meta["views"]:
                meta["duration"] = min(view["duration"] for view in meta["views"])
                meta["fps"] = min(view["fps"] for view in meta["views"])
            if archive_path:
                store.attach_archive(meta, archive_path)
                from ..datasets import load_archive

                data = load_archive(archive_path)
                if data["keypoints2d"].shape[1] != len(meta["views"]):
                    raise ValueError(
                        "archive view count does not match uploaded videos"
                    )
                if any(view["kind"] == "video" for view in meta["views"]):
                    meta["duration"] = min(
                        meta["duration"],
                        min(view["duration"] for view in meta["views"]),
                    )
            store.save(meta)
            return meta
        except Exception:
            # Only this newly created, incomplete upload is removed.
            import shutil

            shutil.rmtree(directory)
            raise

    @app.get("/api/sessions/{session_id}/media/{filename}")
    def media(session_id: str, filename: str):
        meta = store.get(session_id)
        names = {view.get("file") for view in meta["views"]}
        if filename not in names or Path(filename).name != filename:
            raise HTTPException(404)
        return FileResponse(store.directory(session_id) / filename)

    @app.post("/api/sessions/{session_id}/infer")
    def infer(session_id: str, options: InferenceOptions):
        return manager.start(session_id, options.model_dump()).snapshot()

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str, after: int = 0, optimized_after: int = 0):
        if min(after, optimized_after) < 0:
            raise ValueError("cursor must be non-negative")
        return manager.get(job_id).snapshot(after, optimized_after)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        manager.get(job_id).cancelled.set()
        return {"status": "cancelling"}

    @app.get("/api/jobs/{job_id}/export/{kind}")
    def export(
        job_id: str,
        kind: Literal["json", "npz", "gif", "mp4"],
        variant: Literal["original", "optimized"] = "original",
    ):
        task = manager.get(job_id)
        meta = store.get(task.session_id)
        path = export_result(
            task, meta, store.directory(meta["id"]), kind, variant=variant
        )
        return FileResponse(path, filename=path.name)

    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app
