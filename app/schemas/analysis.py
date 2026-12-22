from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.detection import DetectionResult
from app.schemas.routing import RouteDecision, TokenUsage


class ReportModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Observation(ReportModel):
    description: str = Field(min_length=1)
    evidence_ids: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list)


class AnalysisResult(ReportModel):
    scene_description: str
    object_counts: dict[str, Annotated[int, Field(ge=0)]]
    findings: list[Observation]
    potential_risks: list[Observation]
    limitations: list[str]
    summary: str


class VLMAttempt(BaseModel):
    status: Literal["success", "failed"]
    request_ms: float = Field(ge=0)
    finish_reason: Optional[str] = None
    token_usage: Optional[TokenUsage] = None
    stage: Optional[str] = None
    error_type: Optional[str] = None
    errors: list[dict] = Field(default_factory=list)


class VLMResult(BaseModel):
    report: AnalysisResult
    request_ms: float = Field(ge=0)
    token_usage: Optional[TokenUsage] = None
    attempts: list[VLMAttempt] = Field(default_factory=list)


class Comparison(BaseModel):
    subject: str
    status: Literal["consistent", "conflict", "not_comparable"]
    detail: str


class ConsistencyResult(BaseModel):
    status: Literal["consistent", "conflict", "not_comparable"]
    checks: list[Comparison]


class HybridResult(BaseModel):
    detection: DetectionResult
    analysis: VLMResult
    consistency: ConsistencyResult


class WorkflowResult(BaseModel):
    route: RouteDecision
    detection: Optional[DetectionResult] = None
    analysis: Optional[VLMResult] = None
    consistency: Optional[ConsistencyResult] = None
    execution_ms: float = Field(ge=0)
    end_to_end_ms: float = Field(ge=0)
