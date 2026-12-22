from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Float, String, Text, create_engine, func, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, defer, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    instruction: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(12))
    model_config: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(8))
    image_path: Mapped[str] = mapped_column(String(40))
    result: Mapped[dict] = mapped_column(JSON, nullable=True)
    elapsed_ms: Mapped[float] = mapped_column(Float, nullable=True)
    token_usage: Mapped[dict] = mapped_column(JSON, nullable=True)
    error: Mapped[str] = mapped_column(Text, nullable=True)
    # SQLite 按 UTC 存储，API 序列化时补回时区。
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), index=True,
    )


class TaskStorage:
    def __init__(self, database: Path):
        self.engine = create_engine(URL.create("sqlite", database=str(database)), hide_parameters=True)
        self.session = sessionmaker(self.engine, expire_on_commit=False)

    def create_schema(self):
        Base.metadata.create_all(self.engine)

    def create(self, task: Task):
        with self.session.begin() as session:
            session.add(task)

    def finish(self, task_id: str, **fields) -> Task:
        with self.session.begin() as session:
            task = session.get(Task, task_id)
            for name, value in fields.items():
                setattr(task, name, value)
        return task

    def get(self, task_id: str):
        with self.session() as session:
            return session.get(Task, task_id)

    def list(self, offset: int, limit: int):
        with self.session() as session:
            rows = session.scalars(select(Task).options(defer(Task.result)).order_by(
                Task.created_at.desc(), Task.id.desc(),
            ).offset(offset).limit(limit)).all()
            total = session.scalar(select(func.count()).select_from(Task))
        return rows, total
