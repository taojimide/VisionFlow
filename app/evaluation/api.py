from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from app.task_api import TaskId
from app.task_service import TaskError

router = APIRouter(prefix="/api/evaluations", tags=["evaluations"])


def record_path(request, run_id):
    path = request.app.state.evaluations.path(UUID(run_id))
    if path is None:
        raise TaskError(404, "评测记录不存在。")
    return path


@router.get("")
def list_runs(request: Request, offset: int = Query(0, ge=0, le=2_147_483_647),
              limit: int = Query(20, ge=1, le=100)):
    return request.app.state.evaluations.list(offset, limit)


@router.get("/{run_id}")
def get_run(request: Request, run_id: TaskId):
    storage = request.app.state.evaluations
    return storage.read(record_path(request, run_id))


@router.get("/{run_id}/export")
def export_run(request: Request, run_id: TaskId):
    path = record_path(request, run_id)
    return FileResponse(path, media_type="application/json", filename=f"visionflow-evaluation-{path.name}")
