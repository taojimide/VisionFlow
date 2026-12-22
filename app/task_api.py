from datetime import timezone
from typing import Annotated, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, File, Form, Path, Query, Request, UploadFile
from fastapi.responses import FileResponse

from app.task_service import TaskError

router = APIRouter(prefix="/api/tasks")
Mode = Literal["auto", "cv-only", "vlm-only", "hybrid"]
TaskId = Annotated[str, Path(
    pattern=r"^(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})$",
    description="可直接使用任务接口返回的 32 位 ID，也支持带连字符的 UUID。",
)]


def serialize(task, include_result=False):
    data = {
        "id": task.id, "instruction": task.instruction, "mode": task.mode,
        "model_config": task.model_config, "status": task.status,
        "image_url": f"/api/tasks/{task.id}/image",
        "elapsed_ms": task.elapsed_ms, "token_usage": task.token_usage,
        "error": task.error, "created_at": task.created_at.replace(tzinfo=timezone.utc),
    }
    if include_result:
        data["result"] = task.result
    return data


def find_task(request, task_id):
    task = request.app.state.tasks.storage.get(UUID(task_id).hex)
    if task is None:
        raise TaskError(404, "任务不存在。")
    return task


@router.post("", status_code=201)
def create_task(
    request: Request,
    image: UploadFile = File(...),
    instruction: str = Form(..., min_length=1, max_length=4000),
    mode: Mode = Form("cv-only"),
    classes: Optional[str] = Form(None, description="逗号分隔的英文类别，例如 bus,person"),
    confidence: Optional[float] = Form(None, ge=0, le=1),
):
    class_names = None if classes is None else [name.strip() for name in classes.split(",")]
    try:
        task = request.app.state.tasks.submit(image.file, instruction, mode, class_names, confidence)
    finally:
        image.file.close()
    return serialize(task, include_result=True)


@router.get("")
def list_tasks(request: Request, offset: int = Query(0, ge=0, le=2_147_483_647),
               limit: int = Query(20, ge=1, le=100)):
    tasks, total = request.app.state.tasks.storage.list(offset, limit)
    return {"items": [serialize(task) for task in tasks],
            "offset": offset, "limit": limit, "total": total}


@router.get("/{task_id}")
def get_task(request: Request, task_id: TaskId):
    return serialize(find_task(request, task_id), include_result=True)


@router.get("/{task_id}/image")
def get_image(request: Request, task_id: TaskId):
    path = request.app.state.tasks.image_path(find_task(request, task_id))
    return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})
