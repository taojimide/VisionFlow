import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.task_service import MAX_IMAGE_BYTES

ROOT = Path(__file__).resolve().parents[1]
BUS = (ROOT / "data/samples/bus.jpg").read_bytes()


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    directory = tmp_path_factory.mktemp("visionflow")
    with TestClient(create_app(directory)) as api:
        yield api


@pytest.fixture
def client(api_client):
    with patch("app.task_router.request_completion") as route, patch(
        "app.engines.vlm_engine.request_completion"
    ) as vlm:
        route.side_effect = AssertionError("Unconfigured routing mock")
        vlm.side_effect = AssertionError("Unconfigured VLM mock")
        yield api_client, route, vlm


def submit(api, mode="cv-only", data=BUS, **fields):
    return api.post("/api/tasks", data={"instruction": "Count buses and people", "mode": mode, **fields},
                    files={"image": ("../../sample.txt", data, "text/plain")})


def completion(content=None, calls=None):
    return NS(
        choices=[NS(finish_reason="tool_calls" if calls else "stop",
                    message=NS(content=content, tool_calls=calls))],
        usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_local_cv_and_history(client):
    api, route, vlm = client
    assert api.get("/health").json() == {"status": "ok"}
    assert api.get("/docs").status_code == 200
    assert "/api/tasks" in api.get("/openapi.json").json()["paths"]
    reply = submit(api, classes="bus, person")
    assert reply.status_code == 201, reply.text
    task = reply.json()
    assert task["status"] == "success"
    assert task["result"]["detection"]["counts"] == {"bus": 1, "person": 4}
    assert task["elapsed_ms"] > 0
    assert api.get(f"/api/tasks/{task['id']}").json() == task
    listing = api.get("/api/tasks", params={"offset": 0, "limit": 1}).json()
    assert listing["items"][0]["id"] == task["id"]
    assert "result" not in listing["items"][0]
    image = api.get(task["image_url"])
    assert image.content == BUS and image.headers["content-type"] == "image/jpeg"
    hyphenated = str(UUID(task["id"]))
    assert api.get(f"/api/tasks/{hyphenated}/image").content == BUS
    paths = api.get("/openapi.json").json()["paths"]
    for path in ("/api/tasks/{task_id}", "/api/tasks/{task_id}/image"):
        schema = paths[path]["get"]["parameters"][0]["schema"]
        assert "format" not in schema and "pattern" in schema
    route.assert_not_called()
    vlm.assert_not_called()


def test_evaluation_history_detail_and_export(api_client):
    api = api_client
    storage = api.app.state.evaluations
    path = storage.save("vision", {"sources": {"cv-only": "local"}}, [], {"cv-only": {}})
    run_id = path.stem
    assert api.get("/api/evaluations?limit=1").json()["items"][0]["id"] == run_id
    detail = api.get(f"/api/evaluations/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["config"]["sources"] == {"cv-only": "local"}
    exported = api.get(f"/api/evaluations/{run_id}/export")
    assert exported.json() == detail.json()
    assert "attachment" in exported.headers["content-disposition"]
    assert api.get("/api/evaluations/00000000000000000000000000000000").status_code == 404


def test_vlm_and_auto_hybrid(client):
    api, route, vlm = client
    report = json.dumps(dict(scene_description="Road", object_counts={"bus": 1, "person": 4},
                             findings=[], potential_risks=[], limitations=[], summary="Road"))
    vlm.side_effect = None
    vlm.return_value = completion(report)
    result = submit(api, "vlm-only", classes="bus,person")
    assert result.status_code == 201, result.text
    assert result.json()["token_usage"]["vlm"]["total_tokens"] == 15
    assert result.json()["result"]["detection"] is None
    route.assert_not_called()
    route.side_effect = None
    route.return_value = completion(calls=[NS(type="function", function=NS(
        name="inspect_scene", arguments='{"classes":["bus","person"],"instruction":"Inspect"}',
    ))])
    result = submit(api, "auto")
    assert result.status_code == 201, result.text
    task = result.json()
    assert task["result"]["consistency"]["status"] == "consistent"
    assert task["token_usage"]["routing"]["total_tokens"] == 15
    assert task["model_config"]["arguments"]["classes"] == ["bus", "person"]
    assert "data:image/jpeg;base64," in vlm.call_args.args[0][1]["content"][1]["image_url"]["url"]
    explicit = submit(api, "hybrid", classes="bus,person")
    assert explicit.status_code == 201
    assert explicit.json()["result"]["consistency"]["status"] == "consistent"
    route.assert_called_once()


def test_validation_and_failed_history(client, monkeypatch):
    api, _, vlm = client
    assert submit(api, data=b"not a picture").status_code == 415
    assert submit(api, data=BUS[:32]).status_code == 415
    assert submit(api, data=b"a" * (MAX_IMAGE_BYTES + 1)).status_code == 413
    assert submit(api, data=b"a" * (MAX_IMAGE_BYTES + 1024 * 1024 + 1)).status_code == 413
    assert submit(api, classes="nonexistent").status_code == 422
    assert submit(api, "auto", classes="bus").status_code == 422
    assert api.get("/api/tasks/00000000000000000000000000000000").status_code == 404
    seen = []
    storage = api.app.state.tasks.storage
    original_create = storage.create
    def remember(task):
        original_create(task)
        seen.append(task.id)
    monkeypatch.setattr(storage, "create", remember)
    def fail(*args, **kwargs):
        assert storage.get(seen[-1]).status == "running"
        raise ValueError("secret=never-expose")
    vlm.side_effect = fail
    reply = submit(api, "vlm-only")
    assert reply.status_code == 502
    assert "never-expose" not in reply.text
    task_id = reply.json()["error"]["task_id"]
    task = api.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "failed" and task["error"]
    assert task["result"]["analysis"] is None
    assert task["result"]["diagnostics"]["stage"] == "vlm_request"
    assert "never-expose" not in str(task)
    assert api.get(task["image_url"]).content == BUS
    assert task_id in {row["id"] for row in api.get("/api/tasks").json()["items"]}


def test_failed_hybrid_retains_detection_without_raw_response(client):
    api, _, vlm = client
    vlm.side_effect = None
    vlm.return_value = completion('{"invalid": "do-not-expose-test-value"')
    reply = submit(api, "hybrid", classes="bus,person")
    assert reply.status_code == 502
    task_id = reply.json()["error"]["task_id"]
    response = api.get(f"/api/tasks/{task_id}")
    task = response.json()
    assert task["status"] == "failed"
    assert task["result"]["detection"]["counts"] == {"bus": 1, "person": 4}
    assert task["result"]["diagnostics"]["partial_execution"] == "yolo_success"
    assert task["token_usage"]["vlm"]["total_tokens"] == 30
    assert len(task["result"]["diagnostics"]["attempts"]) == vlm.call_count == 2
    assert "do-not-expose-test-value" not in response.text
