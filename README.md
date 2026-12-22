# VisionFlow

VisionFlow 是道路静态图片分析 MVP。支持本地 YOLO 检测、DeepSeek 图像分析、Hybrid 证据协同和原生 Function Calling 自动路由。Vue 工作台提供上传、检测框和证据高亮、任务历史及评测图表。后端采用 FastAPI、SQLAlchemy 和 SQLite，核心业务以 Python 模块化单体实现。

- [架构设计与核心调用链](DESIGN.md)
- [项目总结、真实评测与源码学习路线](PROJECT_SUMMARY.md)
- [阶段开发记录](DEV_PROGRESS.md)
- [第三方许可与素材来源](THIRD_PARTY_NOTICES.md)

## 从干净检出开始

复现环境为 Windows、64 位 Python 3.9.25、Node.js 24 和 pnpm 11。以下在项目根目录的 PowerShell 执行。依赖表固定了 CUDA 12.8 的 PyTorch wheel。使用 CPU 构建或其他平台时，先按 PyTorch 官方安装说明选择对应构建，再安装其余 Python 依赖。

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
New-Item -ItemType Directory -Force data/samples | Out-Null
.\.venv\Scripts\python.exe -c "from pathlib import Path; from shutil import copyfile; import ultralytics; copyfile(Path(ultralytics.__file__).parent / 'assets' / 'bus.jpg', 'data/samples/bus.jpg')"
```

从 Ultralytics 官方发布页取得 YOLO11n 检测权重并保存为项目根目录的 `yolo11n.pt`。若已在本机准备好该权重与样图，可直接复用。无需 COCO 大型数据集即可运行本地服务和测试。只运行 CV-only 及 Mock 测试时无需 API Key。

[YOLO11 权重入口](https://docs.ultralytics.com/models/yolo11/) · [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

### MVP 验证快照

2026-12-22 的 Traffic30 真实联合评测中，CV-only、VLM-only 和 Hybrid 均完成 30/30 张。全量计数准确率分别为 **73.89%、84.44%、80.56%**，MAE 分别为 **0.406、0.261、0.306**。优化前 VLM-only、Hybrid 分别完成 25/30 和 21/30。最新版 VLM-only 有 2 次纠错且均恢复，Hybrid 未触发纠错。这批数据上 VLM-only 的计数表现最佳，Hybrid 的额外价值在检测框和可追溯证据。完整分母、配对比较、Token 和耗时见 [项目总结](PROJECT_SUMMARY.md)。

复核通过 27 项 Pytest、`pip check` 和 `pnpm build`。测试中的云端调用使用 Mock，真实模型评测数字来自本地归档。服务启动见 [Phase 4 后端](#phase-4-后端)，工作台启动见 [Phase 5 前端工作台](#phase-5-前端工作台)。MVP 面向本地运行，样本规模、同步执行与静态图片推断边界见 [已知局限](DESIGN.md#已知局限)。

## COCO Traffic30 失败样本诊断

先在本机运行真实评测并保留产生的 JSON 记录。将下列命令中的 `prior-vlm-run.json` 和 `prior-hybrid-run.json` 替换成本机对应模式的记录文件名。只选择其中失败的样本，每张最多两次可能计费的请求。结果写入独立目录 `runtime/diagnostic_evaluations/`，每次生成新的 UUID 记录。

```cmd
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_datasets/coco_traffic30/manifest.json --modes vlm-only --failed-from runtime/evaluations/prior-vlm-run.json --allow-paid-api --capture-failed-responses --output-dir runtime/diagnostic_evaluations
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_datasets/coco_traffic30/manifest.json --modes hybrid --failed-from runtime/evaluations/prior-hybrid-run.json --allow-paid-api --capture-failed-responses --output-dir runtime/diagnostic_evaluations
```

查看新记录中失败行的 `diagnostics`。其中包含失败阶段、字段位置和类型、结束原因及 Token 用量（上游提供时）。Hybrid 的 `partial_execution: "yolo_success"` 表示检测已完成，并可在 `result.detection` 查看检测框和计数。整个任务仍计为失败，VLM 计数指标也仍按失败处理。

`--capture-failed-responses` 默认关闭。启用后，失败正文经脱敏和 32 KiB 限长保存至 `runtime/diagnostic_responses/`，评测记录只留下文件引用。文件可能含场景描述等敏感内容，仅在本机受控查看，避免直接分享。API 和评测导出不包含正文。再次请求产生的是新响应，历史记录中未保存的原始正文无法恢复。诊断集只含既有失败样本，适合定位问题。

## COCO 交通场景 30 张评测集

从 COCO 官方页面取得 2017 验证集和 instances 标注。将压缩包解压到你选择的本地目录，保持 `val2017/` 和 `annotations_trainval2017/annotations/instances_val2017.json` 布局。仓库提供[人工复核排除清单](evaluation_datasets/coco_traffic30/review_exclusions.json)。以下准备命令会生成 Manifest、统计和预览，Manifest 直接引用本机 JPEG。

[COCO 数据下载](https://cocodataset.org/#download)

```cmd
.\.venv\Scripts\python.exe -m app.evaluation.prepare_coco "path-to-extracted-coco" --review-exclusions evaluation_datasets/coco_traffic30/review_exclusions.json
```

候选图至少有一种指定车辆的官方实例标注，六类中任一类出现 `iscrowd` 即排除。随机种子为 42。每类作为抽样锚点各取 5 张，低、中、高复杂度配额分别为 2、1、2 张，全局去重。低复杂度为 1–2 个指定目标，中复杂度为 3–6 个且类别数至多 2，高复杂度为其余。人工只根据原图排除缺乏道路交通上下文的候选，排除理由随数据集保存。计数直接来自官方非 crowd 实例。

以下命令从项目根目录运行。第一条本地执行，后两条仅在手动传入 `--allow-paid-api` 时调用 DeepSeek，各最多 60 次请求（含纠错重试）。三组使用同一 Manifest。CV-only 和 Hybrid 使用默认 0.25 阈值。

```cmd
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_datasets/coco_traffic30/manifest.json --modes cv-only
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_datasets/coco_traffic30/manifest.json --modes vlm-only --allow-paid-api
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_datasets/coco_traffic30/manifest.json --modes hybrid --allow-paid-api
```

如需在前端同一张图表中比较三组，可使用以下命令。30 张图共需至多 60 次初始云端请求，含纠错重试最多 120 次。运行结束后在“模型评测”刷新记录。除全量计数指标外，`nonzero_counts` 仅保留真值大于 0 的图片×类别单元，准确率分母仍含缺失和失败，MAE 只按有效预测计算。

```cmd
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_datasets/coco_traffic30/manifest.json --modes cv-only vlm-only hybrid --allow-paid-api
```

VLM 的 JSON 解析或报告 Schema 校验失败时，最多发送一次纠错请求。截断、空响应或请求错误仍直接记为失败。重试沿用同一张图片、指令和已有视觉证据。评测的 `reliability.first_attempt_success_rate` 以全部任务为分母，`retry_recovery_rate` 以实际重试任务为分母，无重试时为空。最终成功率见 `task_success_rate`。Token 统计累加所有提供用量的请求，`vlm_attempts_with_token_usage` 记录有用量的请求数。样本的 `elapsed_ms` 和聚合 `latency_ms` 覆盖整个工作流及重试，`vlm_attempts` 保留各次请求的耗时和校验结果。

## Phase 6 离线评测

在项目根目录运行。第一条使用本地 YOLO。第二条在同一批图片、目标类别和分析指令上对比三种显式模式，VLM 使用 Mock。第三条单独评测 Function Calling 路由，使用 Mock 响应并且只校验工具决策。评测命令默认离线。

```cmd
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_examples/bus.json
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_examples/bus.json --modes cv-only vlm-only hybrid --mock-responses evaluation_examples/mock_responses.json
.\.venv\Scripts\python.exe -m app.evaluation.cli evaluation_examples/bus.json --kind routing --mock-responses evaluation_examples/mock_responses.json
.\.venv\Scripts\python.exe -m pytest -q
```

Manifest 格式见 [bus.json](evaluation_examples/bus.json)。`samples` 中图片路径相对 Manifest 所在目录。每一类都必须有明确的人工真值，包括已确认无目标时的 0。

```json
{
  "samples": [
    {
      "id": "bus-scene",
      "image": "../data/samples/bus.jpg",
      "instruction": "统计公交车和行人，并描述道路场景与可见风险。",
      "classes": ["bus", "person"],
      "ground_truth": {"bus": 1, "person": 4}
    }
  ],
  "route_cases": [
    {
      "id": "count-only",
      "instruction": "只统计公交车和行人，置信度阈值为 0.25。",
      "expected_tool": "detect_objects",
      "expected_classes": ["bus", "person"],
      "expected_confidence": 0.25
    }
  ]
}
```

纯语义路由用 `expected_tool: "analyze_image"` 并省略 `expected_confidence`。检测和巡检路由需提供阈值。Mock 响应按模式和指令文本查找，格式见 [mock_responses.json](evaluation_examples/mock_responses.json)。每个条目可包含报告 `content`、`tool_calls`、`usage` 或失败标记 `error`。

| 指标 | 定义 |
|---|---|
| 计数准确率 | 预测恰好等于真值的样本×类别单元数 ÷ 全部指定单元数。缺失和执行失败均计入分母。另记录仅按有效单元计算的准确率。 |
| MAE | 有效单元的 `abs(预测 − 真值)` 均值，同时记录有效、缺失和失败的单元数。CV 未检出指定类别时计 0，VLM 或 Hybrid 省略类别时记缺失；Hybrid 使用报告计数。 |
| 报告格式通过率 | 通过结构校验的报告数 ÷ 计划生成报告的样本数。CV-only 不适用，未生成报告的失败样本留在分母。 |
| 证据引用合法率 | 已通过校验的报告中，可对应本图检测目标的引用次数 ÷ 引用总次数。无引用时显示为空，不按 100% 计算。 |
| 任务成功率 | 工作流成功次数 ÷ 尝试次数。报告合法但部分计数缺失时，任务状态仍为成功，缺失计数单独记录。 |
| P50 / P95 | 对所有尝试的端到端耗时做线性插值，包括失败。从样本验证到工作流结束计时，模型实例的初始化单独发生。 |
| Token | 分别汇总实际返回的输入、输出和总 Token，同时记录返回用量的样本数与平均总 Token。没有用量时保留空值，Mock 用量只用于验证统计。 |
| 路由匹配率 | 分别比较工具、类别集合、阈值（绝对误差不超过 `1e-6`）和所有适用项。路由失败计为不匹配，语义工具的阈值不适用。 |

每次运行将配置、逐样本结果和聚合指标保存到 `runtime/evaluations/<id>.json`。启动后端与前端后，在“模型评测”查看历史、图表和明细，点击“导出 JSON”下载完整记录。也可使用 `GET /api/evaluations`、`GET /api/evaluations/{run_id}` 和 `GET /api/evaluations/{run_id}/export`。单张样图用于联调，Mock 延迟和 Token 仅验证流程。

## Phase 5 前端工作台

使用 Node.js 24 和 pnpm 11。分别打开两个终端，在项目根目录启动后端，在 `frontend/` 启动前端。

```powershell
# 终端 1，项目根目录
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# 终端 2，项目根目录
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

打开 [视觉分析工作台](http://127.0.0.1:5173/)。Vite 将 `/api` 与 `/health` 转发到本机 8000 端口。

如果 CMD 找不到 `pnpm`，用 `where node` 和 `where pnpm` 检查 PATH。安装 Node.js 后可用 `npm install -g pnpm@11.25.0` 安装验证过的版本，再打开新终端。

1. 上传 `data/samples/bus.jpg`，填入“统计公交车和行人”，选择 `CV-only`、`bus` 和 `person`，阈值保持 0.25。提交后检查图片上的编号框、检测列表和数量。此路径使用本地 YOLO。
2. 切到“历史任务”，打开刚才的任务详情，检查原图、状态、路由和耗时。失败任务也可在历史中查看错误。超过一页时可用上一页和下一页浏览。
3. 如需手动验证云端路径，先配置 DeepSeek API Key，再选 `VLM-only`、`Hybrid` 或 `Auto`，提交可能计费。在 Hybrid 报告中点击有效的 `#编号`，对应检测框应高亮。缩放窗口后仍应对齐；缺失的编号标记为“未匹配”。Auto 模式的类别和阈值由模型路由。
4. “模型评测”读取 Phase 6 已保存的离线运行记录。

在 `frontend/` 运行 `pnpm build`，执行 TypeScript 检查并生成 `dist/`。

## Phase 4 后端

在项目根目录使用现有 Python 3.9 虚拟环境，保留本地 `yolo11n.pt`。如尚未安装后端依赖，可单独安装以下包，现有 PyTorch 无需重装。

```powershell
.\.venv\Scripts\python.exe -m pip install fastapi==0.115.14 uvicorn==0.34.3 SQLAlchemy==2.0.41 python-multipart==0.0.20 pytest==8.4.2
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 Swagger UI（`http://127.0.0.1:8000/docs`），展开相应接口并点击 **Try it out**。

1. 执行 `GET /health`，应得到 `{"status":"ok"}`。
2. 在 `POST /api/tasks` 选择 `data/samples/bus.jpg`，填入指令“统计公交车和行人”、模式 `cv-only` 和 `classes=bus,person`。执行后预期 HTTP 201，`status=success`，`result.detection.counts` 显示 1 辆公交车和 4 名行人。
3. 复制返回的 `id`，依次验证 `GET /api/tasks`、`GET /api/tasks/{task_id}` 和 `GET /api/tasks/{task_id}/image`。历史列表使用 `offset` 和 `limit` 分页，完整结果在详情中。
4. 若要手动验证可能计费的 DeepSeek 路径，先配置 API Key，再选择 `vlm-only` 或 `hybrid`，两者均可使用 `classes=bus,person`。选择 `auto` 时留空类别和阈值，由模型路由。若执行失败，响应中的 `error.task_id` 可用于查询失败记录。

上传接受实际格式为 JPEG 或 PNG 的图片，限制 10 MiB 和 2500 万像素。类别为逗号分隔的英文名称。显式模式省略类别时使用项目配置的八类，检测阈值默认为 0.25。SQLite 和原图分别保存至 `runtime/tasks.sqlite3` 和 `runtime/uploads/`。服务按同步工作流执行，POST 等待任务完成。

运行离线测试。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Phase 0 DeepSeek API 验证

本阶段验证 DeepSeek Flash 的工具选择、图片理解和 JSON 输出。三个命令各发起一次非流式 Chat Completions 请求，使用官方端点、关闭思考模式及 SDK 自动重试，SDK 超时设为 60 秒。

## 准备环境

在项目根目录运行 PowerShell。依赖版本已在现有 Python 3.9.25 虚拟环境中核对。

```powershell
# 如果还没有虚拟环境，先运行 python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
```

在项目根目录的 `.env` 中填写 `DEEPSEEK_API_KEY`。终端中已设置的同名变量优先。

## 手动验证

下列命令需要有效 API Key，运行后会向 DeepSeek 发送请求并可能计费。图片以 Base64 data URL 上传。两个图片脚本均接受 JPEG 和 PNG，按文件签名判断格式，原始文件大小上限为 30 MiB。

### 1. 工具选择

```powershell
.\.venv\Scripts\python.exe scripts/test_function_calling.py "只检测公交车和行人，置信度阈值为 0.7"
.\.venv\Scripts\python.exe scripts/test_function_calling.py "只描述图片中的道路环境"
.\.venv\Scripts\python.exe scripts/test_function_calling.py "检测公交车和行人，阈值为 0.6，并分析道路是否被堵塞"
```

验收时分别检查模型是否返回一个 `detect_objects`、`analyze_image`、`inspect_scene`，以及解析后的参数是否对应指令。程序会同时显示结束原因、Token 用量和请求耗时。试用“你好，请打个招呼”观察无工具调用分支。无调用、多调用、未知工具、非法 JSON 或不符合参数约束时，程序会报告原因并以非零状态退出。工具仅用于选择和参数校验。

### 2. 图像理解

```powershell
.\.venv\Scripts\python.exe scripts/test_vision.py data/samples/bus.jpg "描述图中的车辆及其与道路的相对位置"
```

验收时检查回答是否结合实际图片并回应指令，同时查看 Token 用量和耗时。可传入不存在的路径或文本文件检查本地错误提示，这两种输入都会在请求前被拒绝。

### 3. 结构化输出

```powershell
.\.venv\Scripts\python.exe scripts/test_structured_output.py data/samples/bus.jpg
```

验收时检查原始响应、校验后的 JSON、Token 用量和耗时。结果应包含字符串 `scene_description`、非负整数计数映射 `object_counts` 和字符串列表 `limitations`。空白响应、截断、非法 JSON、字段缺失、多余字段和错误类型均应导致非零退出。字段校验通过后，还需对照图片检查描述与计数。

## 官方文档

- [首次调用 API](https://api-docs.deepseek.com/zh-cn/)
- [Tool Calls](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/)
- [图像理解](https://api-docs.deepseek.com/zh-cn/guides/vision/)
- [JSON Output](https://api-docs.deepseek.com/zh-cn/guides/json_mode/)
