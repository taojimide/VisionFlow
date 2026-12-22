# VisionFlow 开发进度

## 结构化输出可靠性优化

- 给两种 VLM 模式的共用 Prompt 加入非空风险对象示例，并明确六个顶层字段都必填。沿用严格报告 Schema。
- JSON 解析或 Schema 校验失败时，把字段位置和错误码反馈给 VLM，最多纠错一次。Hybrid 复用初次 YOLO 检测；终止失败仍保留部分结果。
- 新记录包含首次成功率、重试恢复率、最终成功率、逐次请求及累计 Token 与端到端延迟。历史结果保留原口径。真实对照待手动执行。

## 结构化输出失败诊断 · 第一阶段

- 记录失败阶段、Pydantic `loc` / `type`、`finish_reason` 和可用的 Token 用量。正文采集默认关闭，显式启用后写入独立本地目录，脱敏并限长。
- Hybrid 的 VLM 失败后仍保留 YOLO 检测结果，以 `partial_execution: yolo_success` 标记。任务和 VLM 计数仍按失败归档。
- COCO Traffic30 的 5 个 VLM-only 与 9 个 Hybrid 失败样本已用 Mock 验证筛选。历史记录未被覆盖。新增测试覆盖非法 JSON、缺字段、类型错误、截断、正文脱敏和部分结果持久化。

## COCO 交通场景真实评测数据

- 本地 COCO val2017 的 5,000 张 JPEG 全部成功解码，文件名和尺寸与标注对应，官方标注共 36,781 条实例。870 张交通候选中剔除 92 张包含指定类别 crowd 的图片，再人工排除 14 张明显缺乏交通上下文的候选。
- 使用随机种子 42 生成 30 张分层样本，含 180 个图片×类别单元，其中 67 个非零。独立回查官方标注，确认全部样本的六类计数准确，且六类均无 crowd。
- 本地 YOLO 以 0.25 阈值完成 30/30 张。全量准确率 73.89%（133/180），MAE 0.406；非零真值准确率 41.79%（28/67），MAE 0.955。采样和人工筛选先于推理完成。
- 真实 VLM-only 和 Hybrid 命令须手动显式传入 `--allow-paid-api`。本次只运行真实本地 CV，云端入口仅通过 Mock 测试。17 项测试与前端构建通过。

## Phase 6 · 自动化评测

- `app/evaluation/` 提供严格 Manifest 校验、显式视觉对照、独立路由评分、聚合指标、原子 JSON 存档与只读查询导出。视觉对照使用同一图像、指定类别和分析指令，分别统计零、缺失预测和执行失败。
- 前端“模型评测”展示真实保存的评测记录、计数和延迟图表、路由匹配、逐样本结果和 JSON 导出。数据来源明确标记为本地 CV、Mock 或两者组合。现有任务 API 保持兼容。
- 本地 `bus.jpg` 的 CV-only 计数为 1 辆公交车和 4 名行人，2/2 类别单元与标注一致，单样本 MAE 为 0。VLM-only、Hybrid 的 VLM 部分及 Function Calling 路由用 Mock 验证。未发起真实付费请求。
- `pytest` 共 15 项通过，覆盖计数分母、缺失与失败、P50/P95、证据引用、报告格式与 Token、路由匹配、存档查询与导出，以及原工作流和 API。前端 `pnpm build` 通过。
- 无头 Edge 通过 Vite 代理读取已保存的三组对照及路由记录，验证了对比图表、样本表、Mock 来源提示和 JSON 导出。

## Phase 5 · Vue 分析工作台

- 新增独立 `frontend/` 工程，基于 Vue 3、TypeScript 和 Vite，沿用 FastAPI 的 multipart 上传与任务响应。
- 工作台支持预览、四种推理模式、类别和阈值配置、检测框与结果报告。证据编号按原图坐标比例映射至预览框；历史页提供分页、详情、原图和失败信息。
- `pnpm build` 通过 TypeScript 检查与生产构建。Vite 代理联调通过健康检查、真实 CV-only 上传、分页历史、详情和原图读取；样图实测为 1 辆公交车、4 名行人。无头 Edge 验证了 Hybrid 的 Mock 报告、证据点击高亮和窄屏坐标映射。本阶段未发送付费 API 请求。评测入口待 Phase 6 实现。

## Phase 4 · FastAPI 与 SQLite

- `app/main.py` 管理服务生命周期，共享每个进程内的 CV 和 VLM 引擎。同步接口在线程池执行，YOLO 调用由锁串行化。
- `app/task_api.py` 提供健康检查、上传、分页历史、详情和原图接口。`app/task_service.py` 负责上传校验、路由执行、状态更新和安全错误信息。`app/task_storage.py` 使用短生命周期事务访问 SQLite。
- `tasks` 表记录 UUID、原始指令、执行模式、模型和路由参数、状态、相对图像路径、完整结果、耗时、Token 用量、错误和 UTC 创建时间。接收有效请求后先提交 `running`，推理完成后另开事务保存 `success` 或 `failed`。进程意外终止可能留下 `running` 记录。
- Pytest 与 TestClient 覆盖真实本地 CV、Mock VLM 与自动路由、Hybrid、原图回读、分页和失败持久化。样图实测为 1 辆公交车和 4 名行人。未发送真实 DeepSeek 请求。

## Phase 0 · DeepSeek API 验证

已建立 Function Calling、图像理解与严格 JSON 校验脚本。Phase 2 将工具路由迁入正式模块，原 Function Calling 脚本继续作为手动验证入口。

## Phase 1 · 本地视觉引擎

已实现 YOLO11n 的 CPU 和 GPU 推理。样图 `data/samples/bus.jpg` 在阈值 0.25 下检出 1 辆公交车、4 名行人。

## Phase 2 · 动态路由与工具执行

- `TaskRouter` 支持显式和 Function Calling 路由。两种模式共用工具参数校验，检测默认阈值为 0.25。
- `RouteDecision` 记录原始指令、工具、校验后的参数、来源、路由耗时、Token 用量和结束原因。显式路由的 Token 用量为 `null`。
- `WorkflowExecutor` 通过 `ToolRegistry` 分派。已接通 `detect_objects`，`analyze_image` 和 `inspect_scene` 会返回尚未接通的错误。
- 离线 Mock 覆盖两种路由、执行分派、拒绝异常模型响应与未接通工具。显式模式在本地样图上输出 `{"bus": 1, "person": 4}`，原图 810 × 1080。Phase 2 的真实 API 验收待手动运行。

在项目根目录运行 PowerShell。显式模式直接使用指定工具和参数，原始指令随结果保留。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/test_workflow.py data/samples/bus.jpg "统计公交车和行人" --mode explicit --tool detect_objects --classes bus person
```

配置好 `DEEPSEEK_API_KEY` 后，可手动运行自动路由。此命令将指令和工具定义发送至 DeepSeek，可能计费，图片由本地 YOLO 读取。

```powershell
.\.venv\Scripts\python.exe scripts/test_workflow.py data/samples/bus.jpg "只检测并统计公交车和行人，置信度阈值为 0.25" --mode auto
```

验收时检查 `route.source` 为 `function_calling`、`route.tool_name` 为 `detect_objects`，参数应与指令一致；同时检查 Token 用量及检测结果。

## Phase 3 · VLM 与 Hybrid 协同推理

场景发现和风险条目省略 `evidence_ids` 时按空列表处理。提供引用时，编号仍须为 JSON 正整数，Hybrid 会检查编号是否存在。

- `analyze_image` 将原图和指令交给 VLM。`inspect_scene` 先执行 YOLO，再将编号、英文类别、置信度、原图边界框和计数作为证据随原图传给 VLM。
- 两种模式共用 `AnalysisResult`。为公平比较，显式运行时传入相同的 `classes`。VLM-only 省略该参数时使用路由枚举中的全部八类。
- Hybrid 按指定类别比较计数。YOLO 未检出的类别计为 0，VLM 未报告的类别标记为不可比较。计数差异、越界类别或不存在的检测编号标记为冲突。整体判定按冲突、不可比较、一致的顺序取优先级，保留两方原始结果。
- 统一输出包含 `route`、`detection`、`analysis`、`consistency`、`execution_ms` 和 `end_to_end_ms`。端到端耗时为路由与执行耗时之和。CV 推理耗时见 `detection.inference_ms`，VLM 请求往返耗时见 `analysis.request_ms`。路由和 VLM 的 Token 用量分别记录。
- 六项离线 Mock 测试通过，覆盖两种路由、结构化输出、图像与检测证据传递、一致性三态，以及空响应、截断、非法 JSON、缺字段和非法类型等异常。真实 API 验收由用户手动运行。

在项目根目录用 PowerShell 执行以下命令。第一条为本地 CV，其余三条需要配置 `DEEPSEEK_API_KEY`，可能计费。显式 VLM-only 和 Hybrid 各发起一次 VLM 请求；自动模式先发起路由请求，选到 VLM 或 Hybrid 工具时再发起一次分析请求。

```powershell
.\.venv\Scripts\python.exe scripts/test_workflow.py data/samples/bus.jpg "统计公交车和行人" --mode explicit --tool detect_objects --classes bus person
.\.venv\Scripts\python.exe scripts/test_workflow.py data/samples/bus.jpg "统计公交车和行人，并描述场景与潜在风险" --mode explicit --tool analyze_image --classes bus person
.\.venv\Scripts\python.exe scripts/test_workflow.py data/samples/bus.jpg "统计公交车和行人，并描述场景与潜在风险" --mode explicit --tool inspect_scene --classes bus person
.\.venv\Scripts\python.exe scripts/test_workflow.py data/samples/bus.jpg "检测并统计公交车和行人，同时描述道路场景和潜在风险" --mode auto
```
