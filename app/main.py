import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from app.engines.cv_engine import CVEngine
from app.engines.vlm_engine import VLMEngine
from app.evaluation.api import router as evaluation_router
from app.evaluation.storage import EvaluationStorage
from app.task_api import router
from app.task_router import TaskRouter
from app.task_service import MAX_IMAGE_BYTES, TaskError, TaskService
from app.task_storage import TaskStorage
from app.tool_registry import ToolRegistry
from app.workflow_executor import WorkflowExecutor

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("uvicorn.error")


class RequestBoundary:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_upload = scope["method"] == "POST" and scope["path"].rstrip("/") == "/api/tasks"
        received = 0
        started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_IMAGE_BYTES + 1024 * 1024:
                raise HTTPException(413)
            return message

        async def track_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive if is_upload else receive, track_send)
        except Exception as error:
            logger.error("request_failed method=%s type=%s", scope["method"], type(error).__name__)
            if started:
                raise RuntimeError("响应传输失败。") from None
            response = JSONResponse(status_code=500, content={"error": {"message": "服务内部错误。"}})
            await response(scope, receive, send)


def create_app(data_dir: Path = ROOT / "runtime", weights: Path = ROOT / "yolo11n.pt"):
    @asynccontextmanager
    async def lifespan(app):
        directory = data_dir.resolve()
        uploads = directory / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        storage = TaskStorage(directory / "tasks.sqlite3")
        try:
            await run_in_threadpool(storage.create_schema)
            cv = await run_in_threadpool(CVEngine, weights)
            lock = Lock()

            def detect(image_path, **arguments):
                # 共享模型实例，串行访问 Ultralytics 的可变 predictor。
                with lock:
                    return cv.detect(image_path, **arguments)

            executor = WorkflowExecutor(ToolRegistry(detect, VLMEngine()))
            app.state.tasks = TaskService(storage, uploads.resolve(), TaskRouter(), executor, weights.stem)
            app.state.evaluations = EvaluationStorage(directory / "evaluations")
            yield
        finally:
            await run_in_threadpool(storage.engine.dispose)

    app = FastAPI(title="VisionFlow", lifespan=lifespan)
    app.add_middleware(RequestBoundary)
    app.include_router(router)
    app.include_router(evaluation_router)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.exception_handler(TaskError)
    async def task_error(request: Request, error: TaskError):
        return JSONResponse(status_code=error.status_code, content={
            "error": {"message": str(error), "task_id": error.task_id},
        })

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        fields = [{"field": ".".join(map(str, item["loc"])), "type": item["type"]}
                  for item in error.errors()]
        return JSONResponse(status_code=422, content={
            "error": {"message": "请求参数无效。", "fields": fields},
        })

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException):
        return JSONResponse(status_code=error.status_code, headers=error.headers, content={
            "error": {"message": "请求无法处理。"},
        })

    return app


app = create_app()
