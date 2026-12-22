# VisionFlow MVP 设计

截至 2026-12-22，VisionFlow 是面向道路静态图片的多模态分析工作台。交付包含本地检测、云端图像理解、显式与动态路由、任务历史、评测和失败诊断。服务采用模块化单体，由同一个 Python 进程组合路由、模型和持久化模块，Vue 前端通过 HTTP 使用服务。

## 技术栈

| 层 | 实现 |
|---|---|
| 前端 | Vue 3、TypeScript、Vite、pnpm；开发代理转发 `/api` 和 `/health` |
| 服务 | Python 3.9.25、FastAPI 0.115.14、Uvicorn 0.34.3、Pydantic 2.13.5 |
| 数据 | SQLAlchemy 2.0.41、SQLite；图片和评测记录存本地文件 |
| 本地视觉 | YOLO11n、Ultralytics 8.4.236、PyTorch 2.8.0+cu128；支持 CPU 和 CUDA |
| 云端 | OpenAI Python SDK 2.48.0 调用 DeepSeek 官方 Chat Completions，`deepseek-flash`、关闭深度思考和 SDK 自动重试 |
| 验证 | Pytest、FastAPI TestClient、Mock 传输、真实本地 YOLO、vue-tsc 与 Vite 构建 |

## 在线任务调用链

```text
Vue App.vue → src/api.ts → POST /api/tasks
  → task_api → TaskService → 验证上传并以 UUID 保存原图 → TaskStorage 写入 running
  → TaskRouter → RouteDecision → WorkflowExecutor → ToolRegistry
      detect_objects → CVEngine
      analyze_image  → VLMEngine
      inspect_scene  → CVEngine → EvidenceBuilder → VLMEngine → compare_detection
  → WorkflowResult / 安全诊断 → TaskStorage 写入 success 或 failed
```

- 显式模式由调用方指定工具与参数。Auto 通过原生 Function Calling 得到单一工具，用 Pydantic 验证名称、类别、阈值和参数形状。注册表负责分派，执行器在边界再次校验。路由阶段只发送文本指令和工具定义。
- 服务启动时创建进程级模型实例。同步接口在线程池执行，YOLO 的可变 predictor 由锁保护。SQLite Session 按访问操作创建，推理期间没有打开用于任务写入的事务。
- YOLO 通过模型自身类别表过滤，将 Tensor 转成 Python 数据。边界框是原图像素坐标 `xyxy`，前端按原图宽高映射到实际图像容器。报告引用的 `evidence_ids` 可高亮检测框。
- VLM-only 和 Hybrid 共用严格的 `AnalysisResult`。Hybrid 将原图和 YOLO 证据一起发送，允许模型给出不同判断。计数缺失属于不可比较，计数差异、范围外类别或不存在的引用属于冲突。保留原始结果。引用 ID 存在仅说明格式和关联合法。
- Pydantic 校验失败或 JSON 无法解析时，VLM 层用脱敏的字段位置与错误码最多纠错一次，保留原图、指令和证据。空响应、截断、传输失败等直接结束。Hybrid 在 VLM 终止失败时保留检测结果及 `yolo_success` 标记，任务最终状态为失败。
- 评测诊断记录逐次请求与累计用量；可选正文采集保存脱敏限长的本地副本。该副本独立于 API 导出。思考模式和 SDK 自动重试关闭与应用层纠错属于不同层面的设置。

## API 与数据边界

- `GET /health` 提供进程健康检查。
- `POST /api/tasks` 以 multipart 接收图片、指令、模式及显式配置，返回任务；`GET /api/tasks` 分页，详情和原图分别位于 `/{task_id}` 和 `/{task_id}/image`。
- `GET /api/evaluations` 分页，`/{run_id}` 取详情，`/{run_id}/export` 下载 JSON。评测由 CLI 执行，HTTP 只读。
- `runtime/tasks.sqlite3` 的 tasks 表保存 UUID、指令、配置、状态、相对图片路径、结构化结果、耗时、Token、错误和 UTC 时间。`runtime/uploads/` 保存 JPEG/PNG。服务按文件签名、解码、尺寸和大小校验上传。
- `runtime/evaluations/` 以独立 UUID JSON 保存完整评测配置、逐样本结果与指标。失败诊断可单独写入 `runtime/diagnostic_evaluations/`。评测默认本地或 Mock，真实云端视觉评测需要显式授权参数。

## 评测调用链与口径

```text
evaluation.cli → Manifest → evaluate_vision → TaskRouter.route_explicit → WorkflowExecutor
                           → evaluate_routing → TaskRouter.route_auto
  → metrics → EvaluationStorage → evaluation.api → EvaluationPage.vue
```

视觉三组使用同一图像、类别和分析任务。计数准确率分母包含零、缺失和失败。MAE 只统计有效预测，必须连同有效数阅读。非零真值口径单独统计。首次成功率按全部任务，恢复率按发生重试的任务，无重试时为空。端到端耗时含纠错，YOLO 推理和 VLM 请求往返另有字段。真实结果及配对比较见 [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)。

## 已知局限

- 同步服务针对本地 MVP。未实现认证、任务队列或异常退出后的任务恢复，崩溃可留下 `running` 记录。
- Traffic30 是从 COCO val2017 分层抽取并人工筛除弱交通上下文后的 30 张图。样本量、类别分布、网络时延和云端输出波动限制了外推。全量前后比较同时改变 Prompt 和纠错策略，无法独立估计两者贡献。
- YOLO 和 VLM 均可能漏检或误计。证据引用合法率只检查引用编号，场景和风险文本未做人工基准评分。静态图像不足以直接测定车速、运动状态和现实距离。
- 归档保存已返回的 Token，用量缺失不会按零计。旧失败记录缺少字段和正文，后来重跑捕获的是新响应。脱敏副本仍应受控保存。
