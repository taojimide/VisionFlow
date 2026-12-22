from pydantic import BaseModel, Field


class DetectionObject(BaseModel):
    id: int = Field(ge=1)
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox: tuple[float, float, float, float]


class DetectionResult(BaseModel):
    model: str
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    objects: list[DetectionObject]
    counts: dict[str, int]
    inference_ms: float = Field(ge=0)
