import json
import os
import re
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4


MAX_RESPONSE_BYTES = 32 * 1024
SENSITIVE = re.compile(
    r'(?i)data:[\w.+/-]+;base64,[A-Za-z0-9+/=]+'
    r'|\b(?:sk|ds)-[A-Za-z0-9_-]{8,}'
    r'|\bBearer\s+[A-Za-z0-9._~+/=-]+'
    r'|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
)


class ResponseCapture:
    def __init__(self, directory: Path):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix="run-", dir=directory))

    def save(self, raw: str):
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if key:
            raw = raw.replace(key, "[REDACTED]")
        raw = SENSITIVE.sub("[REDACTED]", raw).encode("utf-8", errors="replace")
        data = {"text": raw[:MAX_RESPONSE_BYTES].decode("utf-8", errors="ignore"),
                "truncated": len(raw) > MAX_RESPONSE_BYTES}
        path = self.directory / f"{uuid4().hex}.json"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False)
        return f"{self.directory.name}/{path.name}"
