# VisionFlow MVP 项目总结

截至 2026-12-22，VisionFlow 完成了从道路图片上传到检测、理解、结果展示、可回查历史和离线评测的闭环。详细架构见 [DESIGN.md](DESIGN.md)，启动和复现实验见 [README.md](README.md)。

## 实现范围

- **工作台**支持 CV-only、VLM-only、Hybrid、Auto，展示原图、检测框、报告、证据高亮、路由、耗时和 Token。
- **后端**使用 FastAPI、SQLAlchemy 和 SQLite，复用进程级 YOLO，负责上传校验、模型执行及任务持久化。
- **模型**使用本地 YOLO11n 和 DeepSeek Flash。原生 Function Calling 只做有限路由，Python 执行显式的工具流程和一致性检查。
- **评测**使用同一 Manifest 对比三种显式模式，单独评测路由；Vue 页面读取真实存档，展示图表、逐样本结果和 JSON 导出。

## 真实评测

最新联合运行发布于 2026-12-22 14:20（北京时间），使用同一份 Traffic30 Manifest、六个类别、180 个图片×类别单元，其中 67 个非零真值单元。CV 阈值为 0.25。CV-only 为真实本地推理，VLM-only 与 Hybrid 的 VLM 阶段为真实 DeepSeek 请求。

| 模式 | 最终成功 | 全量准确率 / MAE | 非零准确率 / MAE | 端到端 P50 / P95 | 总 Token |
|---|---:|---:|---:|---:|---:|
| CV-only | 30/30 | 73.89%（133/180）/ 0.406 | 41.79%（28/67）/ 0.955 | 25.1 / 56.9 ms | 不适用 |
| VLM-only | 30/30 | **84.44%（152/180）/ 0.261** | **61.19%（41/67）/ 0.672** | 2397.4 / 3761.3 ms | 28,880 |
| Hybrid | 30/30 | 80.56%（145/180）/ 0.306 | 53.73%（36/67）/ 0.746 | 2463.5 / 3069.1 ms | 36,656 |

来源为本地联合评测记录 `76ba727d1d4743a8a45af25423ed170a`。归档 JSON 和图片留在本机。Hybrid 比 VLM-only 多消耗 7,776 Token，在这批样本上计数准确率和 MAE 均落后。Hybrid 的 202/202 个引用能对应现有检测编号，引用合法率只衡量编号存在性。

## 可靠性优化前后

| 模式 | 优化前全量任务成功 | 优化后首次成功 | 实际重试恢复 | 优化后最终成功 |
|---|---:|---:|---:|---:|
| CV-only | 30/30 | 30/30 | 无重试 | 30/30 |
| VLM-only | 25/30 | 28/30 | 2/2 | 30/30 |
| Hybrid | 21/30 | 30/30 | 无重试 | 30/30 |

优化前的全量准确率为 CV-only 73.89%、VLM-only 68.89%、Hybrid 55.56%，失败计入分母。优化后的提升同时包含可用报告增多与计数变化。前后都使用同一份标注，且 Prompt 与重试同时变更，云端推理也有波动，无法单独归因。只比较优化前已共同成功的 18 张图，可得到以下配对结果。

| 模式 | 全量准确率 / MAE，优化前 → 后 | 非零准确率 / MAE，优化前 → 后 |
|---|---|---|
| CV-only | 75.93% / 0.380 → 75.93% / 0.380 | 42.50% / 0.950 → 42.50% / 0.950 |
| VLM-only | 84.26% / 0.287 → 87.04% / 0.259 | 57.50% / 0.775 → 65.00% / 0.700 |
| Hybrid | 79.63% / 0.352 → 81.48% / 0.296 | 52.50% / 0.875 → 55.00% / 0.750 |

基线的本地记录 ID 依次为 `e2a96ab411eb47e29b37840efcb8ba16`、`471c7b6b320c48a487bb62003d20f8f1`、`228ad80d1f5a4612b1c6bf97c2ed4f2a`。共同子集含 108 个计数单元和 40 个非零单元，三组原始 MAE 使用各自的有效样本分母。

此前的失败子集诊断是另一轮真实请求。VLM-only 复现 1/5、Hybrid 复现 2/9，定位到 `potential_risks` 字符串条目和缺失 `summary`。随后改进共同 Prompt，在 VLM 层最多纠错一次并记录每次尝试。首轮失败独立记录，Hybrid 检测只执行一次。两组本地诊断记录 ID 为 `406104ae20df471ab7134acbf57a9d33` 和 `ac2eb41342aa438e93bdd8cc9a34b987`。

## 测试与局限

2026-12-22 复核为 **27 项 Pytest 通过**，依赖检查与前端生产构建通过。TestClient 的 CV 路径调用真实本地 YOLO，云端分支和错误恢复使用 Mock。历史无头浏览器联调验证了本地上传、证据高亮和评测导出。本次整理只读取真实评测归档。

Traffic30 是小规模、定向抽样的静态图像集，结果不能外推为通用路况判断性能。计数 MAE 必须结合有效样本数、失败数和非零真值口径。云端 P95 受网络、样本及重试影响。系统采用本地同步架构，功能边界见 [设计局限](DESIGN.md#已知局限)。

## 源码学习与面试准备

建议沿一次任务和一次评测各追踪一遍。

| 顺序 | 源码 | 自查问题 |
|---|---|---|
| 1 | [main.py](app/main.py)、[task_api.py](app/task_api.py)、[task_service.py](app/task_service.py)、[task_storage.py](app/task_storage.py) | 模型在哪加载？为什么同步路由不会堵塞事件循环？何时提交 running 和终态？ |
| 2 | [task_router.py](app/task_router.py)、[routing.py](app/schemas/routing.py)、[tool_registry.py](app/tool_registry.py)、[workflow_executor.py](app/workflow_executor.py) | 显式和自动路由如何共享校验？如何防止任意工具被执行？ |
| 3 | [cv_engine.py](app/engines/cv_engine.py)、[evidence.py](app/evidence.py)、[ImageViewer.vue](frontend/src/ImageViewer.vue) | 模型类别编号、目标 ID 和原图坐标分别在哪里转换？ |
| 4 | [vlm_engine.py](app/engines/vlm_engine.py)、[analysis.py](app/schemas/analysis.py)、[vlm_failure.py](app/vlm_failure.py)、[consistency.py](app/consistency.py) | 为什么校验错误才是纠错候选？为什么重试不重跑 YOLO？部分执行结果如何表示？ |
| 5 | [runner.py](app/evaluation/runner.py)、[metrics.py](app/evaluation/metrics.py)、[storage.py](app/evaluation/storage.py) | 零、缺失、失败如何分别计入？为什么要做共同成功样本分析？ |

面试中可用「目标、实现取舍、真实数据、边界」讲述：项目将本地检测与云端报告整合成可追踪工作流；同步单体适合先验证闭环；结构化纠错在这一轮恢复了两份 VLM-only 报告；Hybrid 提供可核查证据，但这批数据上未改善计数表现。用真实结果说明取舍，避免将 Mock 或单次成功率解释为泛化能力。
