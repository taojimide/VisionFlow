import logging
from io import BytesIO
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from openai import APIError
from PIL import Image, JpegImagePlugin, PngImagePlugin

from app.schemas.analysis import WorkflowResult
from app.schemas.routing import COUNT_CLASSES
from app.task_storage import Task, TaskStorage
from app.vlm_failure import VLMFailure

logger = logging.getLogger("uvicorn.error")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
IMAGE_SUFFIXES = {"JPEG": ".jpg", "PNG": ".png"}
EXPLICIT_TOOLS = {
    "cv-only": "detect_objects", "vlm-only": "analyze_image", "hybrid": "inspect_scene",
}


class TaskError(Exception):
    def __init__(self, status_code, message, task_id=None):
        super().__init__(message)
        self.status_code = status_code
        self.task_id = task_id


class TaskService:
    def __init__(self, storage: TaskStorage, uploads: Path, router, executor, cv_model: str):
        self.storage = storage
        self.uploads = uploads
        self.router = router
        self.executor = executor
        self.cv_model = cv_model

    def submit(self, image, instruction, mode, classes, confidence) -> Task:
        if not instruction.strip():
            raise TaskError(422, "分析指令不能为空。")
        decision = None
        if mode == "auto":
            if classes is not None or confidence is not None:
                raise TaskError(422, "Auto 模式由路由决定类别和阈值。")
        else:
            arguments = {"classes": list(COUNT_CLASSES) if classes is None else classes}
            if mode != "cv-only":
                arguments["instruction"] = instruction
            if confidence is not None:
                arguments["confidence"] = confidence
            try:
                decision = self.router.route_explicit(instruction, EXPLICIT_TOOLS[mode], arguments)
            except ValueError:
                raise TaskError(422, "类别或置信度参数无效。") from None

        data = image.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise TaskError(413, "图片大小不得超过 10 MiB。")
        # 显式选用 JPEG/PNG 解码器，避免 Ultralytics 的其他格式回退。
        if data.startswith(b"\xff\xd8\xff"):
            decoder = JpegImagePlugin.JpegImageFile
        elif data.startswith(b"\x89PNG\r\n\x1a\n"):
            decoder = PngImagePlugin.PngImageFile
        else:
            raise TaskError(415, "请上传有效的 JPEG 或 PNG 图片。")
        try:
            with decoder(BytesIO(data)) as decoded:
                suffix = IMAGE_SUFFIXES[decoded.format]
                if decoded.width * decoded.height > MAX_IMAGE_PIXELS:
                    raise TaskError(413, "图像像素数超过上限。")
                decoded.verify()
            with decoder(BytesIO(data)) as decoded:
                decoded.load()
        except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
            raise TaskError(415, "请上传有效的 JPEG 或 PNG 图片。") from None

        task_id = uuid4().hex
        path = self.uploads / f"{task_id}{suffix}"
        config = {
            "cv_model": self.cv_model if mode != "vlm-only" else None,
            "routing_model": "deepseek-flash" if mode == "auto" else None,
            "vlm_model": "deepseek-flash" if mode in ("auto", "vlm-only", "hybrid") else None,
            "arguments": decision.arguments if decision else None,
        }
        try:
            with path.open("xb") as target:
                target.write(data)
            self.storage.create(Task(
                id=task_id, instruction=instruction, mode=mode, model_config=config,
                status="running", image_path=path.name,
            ))
        except FileExistsError:
            raise
        except Exception:
            path.unlink(missing_ok=True)
            raise

        start = perf_counter()
        usage = {"routing": None, "vlm": None}
        try:
            if decision is None:
                decision = self.router.route_auto(instruction)
                config["arguments"] = decision.arguments
                if decision.tool_name == "detect_objects":
                    config["vlm_model"] = None
                if decision.tool_name == "analyze_image":
                    config["cv_model"] = None
            if decision.token_usage is not None:
                usage["routing"] = decision.token_usage.model_dump()
            result = self.executor.execute(decision, path)
            if result.analysis is not None and result.analysis.token_usage is not None:
                usage["vlm"] = result.analysis.token_usage.model_dump()
            payload = result.model_dump(mode="json")
        except Exception as error:
            # 上游正文可能包含敏感内容，日志仅记录任务 ID 和异常类型。
            logger.warning("task_failed id=%s type=%s", task_id, type(error).__name__)
            upstream = isinstance(error, (APIError, ValueError)) and mode != "cv-only"
            message = "模型请求或模型输出校验失败。" if upstream else "工作流执行失败。"
            failure_result = None
            if isinstance(error, VLMFailure):
                diagnostics = error.metadata()
                usage["vlm"] = diagnostics["token_usage"]
                elapsed = (perf_counter() - start) * 1000
                failed_workflow = error.partial_result or WorkflowResult(
                    route=decision, execution_ms=elapsed, end_to_end_ms=elapsed + decision.elapsed_ms,
                )
                failure_result = failed_workflow.model_dump(mode="json")
                failure_result["diagnostics"] = diagnostics
            self.storage.finish(
                task_id, status="failed", error=message, model_config=config,
                elapsed_ms=(perf_counter() - start) * 1000, token_usage=usage,
                result=failure_result,
            )
            raise TaskError(502 if upstream else 500, message, task_id) from None

        task = self.storage.finish(
            task_id, status="success", result=payload, model_config=config,
            elapsed_ms=(perf_counter() - start) * 1000, token_usage=usage,
        )
        logger.info("task_succeeded id=%s mode=%s", task_id, mode)
        return task

    def image_path(self, task: Task) -> Path:
        allowed = {f"{task.id}{suffix}" for suffix in IMAGE_SUFFIXES.values()}
        path = (self.uploads / task.image_path).resolve()
        if task.image_path not in allowed or path.parent != self.uploads or not path.is_file():
            raise TaskError(404, "任务图片不存在。")
        return path
