import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4


class EvaluationStorage:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()

    def save(self, kind, config, rows, metrics):
        self.directory.mkdir(parents=True, exist_ok=True)
        run_id = uuid4().hex
        record = {
            "id": run_id, "kind": kind,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": config, "rows": rows, "metrics": metrics,
        }
        path = self.directory / f"{run_id}.json"
        temporary = path.with_suffix(".tmp")
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def path(self, run_id: UUID):
        path = self.directory / f"{run_id.hex}.json"
        return path if path.is_file() and path.resolve().parent == self.directory else None

    @staticmethod
    def read(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self, offset, limit):
        paths = sorted(self.directory.glob("*.json"),
                       key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
        items = []
        for path in paths[offset:offset + limit]:
            record = self.read(path)
            items.append({key: record[key] for key in ("id", "kind", "created_at")}
                         | {"sources": record["config"]["sources"]})
        return {"items": items, "total": len(paths), "offset": offset, "limit": limit}
