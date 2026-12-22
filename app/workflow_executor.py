from pathlib import Path
from time import perf_counter
from typing import Union

from app.schemas.analysis import WorkflowResult
from app.schemas.routing import RouteDecision
from app.task_router import validate_arguments
from app.tool_registry import ToolRegistry
from app.vlm_failure import VLMFailure


class WorkflowExecutor:
    def __init__(self, registry: ToolRegistry):
        self._registry = registry

    def execute(self, decision: RouteDecision, image_path: Union[str, Path]) -> WorkflowResult:
        start = perf_counter()
        # 在执行边界重新校验，只分派到注册表中的处理函数。
        arguments = validate_arguments(decision.tool_name, decision.arguments)
        handler = self._registry.resolve(decision.tool_name)
        try:
            result = handler(image_path, **arguments)
        except VLMFailure as error:
            if error.detection is not None:
                elapsed = (perf_counter() - start) * 1000
                error.partial_result = WorkflowResult(
                    route=decision, detection=error.detection, execution_ms=elapsed,
                    end_to_end_ms=decision.elapsed_ms + elapsed,
                )
            raise
        execution_ms = (perf_counter() - start) * 1000
        if decision.tool_name == "inspect_scene":
            outputs = result.model_dump()
        elif decision.tool_name == "analyze_image":
            outputs = {"analysis": result}
        else:
            outputs = {"detection": result}
        return WorkflowResult(
            route=decision, execution_ms=execution_ms,
            end_to_end_ms=decision.elapsed_ms + execution_ms, **outputs,
        )
