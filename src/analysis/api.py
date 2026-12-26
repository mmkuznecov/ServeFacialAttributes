"""A single image upload per analysis, with bounded admission and no internal HTTP."""

import asyncio
import hmac
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .face import Analysis
from .pipeline import MAX_BYTES, MAX_FACES, ImageTooLarge, InvalidImage, Pipeline
from .registry import Unavailable
from .resources import ResourceMonitor, ResourceReport

WEB = Path(__file__).resolve().parents[1] / "web"

log = logging.getLogger(__name__)
MEDIA = ("application/octet-stream", "image/jpeg", "image/png", "image/webp")
UPLOAD = {
    "requestBody": {
        "required": True,
        "content": {
            **{mime: {"schema": {"type": "string", "format": "binary"}} for mime in MEDIA},
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["image"],
                    "properties": {"image": {"type": "string", "format": "binary"}},
                }
            },
        },
    }
}


async def read_input(request: Request):
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type not in MEDIA + ("multipart/form-data",):
        raise HTTPException(415, "send JPEG, PNG, WebP or multipart image")
    limit = MAX_BYTES + (16384 if media_type == "multipart/form-data" else 0)

    async def chunks():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "upload too large")
            yield chunk

    if media_type != "multipart/form-data":
        return b"".join([chunk async for chunk in chunks()]), {}
    try:
        form = await MultiPartParser(
            request.headers, chunks(), max_files=1, max_fields=3, max_part_size=1024
        ).parse()
    except MultiPartException as exc:
        raise HTTPException(400, "invalid multipart body") from exc
    try:
        image = form.get("image")
        if not isinstance(image, UploadFile):
            raise HTTPException(422, "image file required")
        return await image.read(), {k: v for k, v in form.items() if isinstance(v, str)}
    finally:
        await form.close()


def create_app(pipeline: Pipeline | None = None, *, capacity=2, timeout=30.0, token=None):
    if capacity < 1 or timeout <= 0:
        raise ValueError("positive capacity and timeout required")
    pipeline = pipeline or Pipeline()
    registry = pipeline.registry
    catalog = registry.catalog
    metrics = CollectorRegistry()
    duration = Histogram(
        "face_analysis_seconds", "Analysis duration including upload", ["status"], registry=metrics
    )
    failures = Counter(
        "face_feature_errors", "Failed feature evaluations", ["feature", "reason"], registry=metrics
    )

    monitor = ResourceMonitor(capacity, metrics)

    @asynccontextmanager
    async def lifespan(app):
        if threads := os.getenv("FACE_OPENCV_THREADS"):
            cv2.setNumThreads(int(threads))
        app.state.slots = asyncio.Semaphore(capacity)
        pool = app.state.pool = ThreadPoolExecutor(max_workers=capacity, thread_name_prefix="face")
        app.state.ready = False
        try:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    pool, registry.warmup, catalog.detector
                )
                app.state.ready = True
            except Exception:
                log.exception("Detector unavailable at startup")
            monitor.start()
            sampler = asyncio.create_task(monitor.run())
            try:
                yield
            finally:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
        finally:
            app.state.ready = False
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)

    async def authorize(request: Request):
        if token and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()
        ):
            raise HTTPException(
                401, "bearer token required", headers={"WWW-Authenticate": "Bearer"}
            )

    app = FastAPI(title="ServeFacialAttributes", version="2.0", lifespan=lifespan)
    protected = [Depends(authorize)]

    @app.get("/", include_in_schema=False)
    async def console():
        return FileResponse(
            WEB / "index.html",
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; "
                "style-src 'self' 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'",
                "Referrer-Policy": "no-referrer",
            },
        )

    app.mount("/ui", StaticFiles(directory=WEB), name="ui")

    @app.get("/v1/resources", dependencies=protected, response_model=ResourceReport)
    async def resources(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return monitor.report()

    @app.get("/health/live")
    async def live():
        return {"live": True}

    @app.get("/health/ready")
    async def ready():
        if not app.state.ready:
            raise HTTPException(503, "detector unavailable")
        return {"ready": True}

    @app.get("/metrics", dependencies=protected)
    async def prometheus():
        return Response(generate_latest(metrics), media_type="text/plain; version=0.0.4")

    @app.get("/v1/profiles", dependencies=protected)
    async def profiles():
        return catalog.profiles

    @app.get("/v1/models", dependencies=protected)
    def models():
        return {
            "detector": catalog.detector,
            "models": registry.describe(),
            "profiles": catalog.profiles,
        }

    def release_slot():
        monitor.active -= 1
        app.state.slots.release()

    @app.post("/v1/analyze", dependencies=protected, response_model=Analysis, openapi_extra=UPLOAD)
    async def analyze(
        request: Request,
        features: str | None = None,
        profile: str | None = None,
        max_faces: int | None = None,
    ):
        start = monotonic()
        status = 500
        slots = app.state.slots
        acquired = False
        try:
            await ready()
            if slots.locked():
                raise HTTPException(503, "busy", headers={"Retry-After": "1"})
            await slots.acquire()
            monitor.active += 1
            acquired = True
            async with asyncio.timeout(timeout):
                data, form = await read_input(request)
                try:
                    count = int(max_faces if max_faces is not None else form.get("max_faces", 8))
                    if not 1 <= count <= MAX_FACES:
                        raise ValueError("invalid max_faces")
                    features = features if features is not None else form.get("features")
                    profile = profile if profile is not None else form.get("profile")
                    if features is not None and len(features) > 1024:
                        raise ValueError("too many features")
                    names = [name.strip() for name in features.split(",")] if features else None
                    selected = pipeline.resolve(names, profile)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc

                def compute():
                    result = pipeline.analyze(
                        data, features=selected, max_faces=count, deadline=start + timeout
                    )
                    for face in result.faces:
                        for name, error in face.errors.items():
                            failures.labels(name, error).inc()
                    return result.model_dump_json()

                work = asyncio.get_running_loop().run_in_executor(app.state.pool, compute)

                def finished(future):
                    release_slot()
                    if not future.cancelled():
                        future.exception()  # consume late exceptions after HTTP timeout

                work.add_done_callback(finished)
                acquired = False  # release only when the underlying thread stops
                payload = await asyncio.shield(work)
                status = 200
                return Response(
                    payload, media_type="application/json", headers={"Cache-Control": "no-store"}
                )
        except HTTPException as exc:
            status = exc.status_code
            raise
        except InvalidImage as exc:
            status = 413 if isinstance(exc, ImageTooLarge) else 400
            raise HTTPException(status, str(exc)) from exc
        except TimeoutError as exc:
            status = 504
            raise HTTPException(status, "analysis timed out") from exc
        except Unavailable as exc:
            status = 503
            raise HTTPException(status, "model unavailable") from exc
        except Exception as exc:
            log.exception("Analysis failed")
            raise HTTPException(500, "analysis failed") from exc
        finally:
            if acquired:
                release_slot()
            elapsed = monotonic() - start
            monitor.record(status, elapsed)
            duration.labels(str(status)).observe(elapsed)

    return app


app = create_app(
    capacity=int(os.getenv("FACE_CAPACITY", "2")),
    timeout=float(os.getenv("FACE_TIMEOUT", "30")),
    token=os.getenv("FACE_API_KEY"),
)
