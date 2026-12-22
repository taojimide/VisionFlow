# 第三方许可与素材

以下核对范围为项目声明的直接依赖、主要绑定传递依赖和本地测试素材。各软件包的原始许可及通知由上游维护。发布源码与打包分发依赖二进制文件是两种交付范围，后者需要再审查所包含的许可证和通知。

| 组件 | 许可或条款 |
|---|---|
| Ultralytics 8.4.236、Ultralytics THOP、YOLO11n 权重 | Ultralytics 提供 AGPL-3.0 与 Enterprise 方案。当前使用其开源发行版。 |
| PyTorch、TorchVision、python-dotenv、Uvicorn、Starlette、HTTPX | BSD 系列，保留包随附的许可和版权通知。PyTorch CUDA wheel 可能附带其他组件及条款。 |
| Pydantic、FastAPI、SQLAlchemy、Pytest、Vue、Vite、@vitejs/plugin-vue、vue-tsc | MIT。 |
| OpenAI Python SDK、python-multipart、TypeScript | Apache-2.0。 |
| Pillow | MIT-CMU。 |
| DeepSeek API | 远程服务，适用服务条款。OpenAI SDK 的许可证覆盖客户端代码。 |

另核对了 NumPy（BSD）、OpenCV Python 包（Apache-2.0）、Matplotlib（项目许可证）、nvidia-ml-py（BSD）和 Polars（MIT）。LICENSE、NOTICE 和第三方条款以实际分发包为准。

对于当前公开完整源码、直接集成 Ultralytics YOLO 的项目，建议项目代码使用 **AGPL-3.0**。发布者应在首次公开提交前确认所含原创代码的授权权利，然后加上标准许可证全文。如部署修改版供用户通过网络使用，需考虑 AGPL 对对应源码提供方式的要求。具体许可决定由项目权利人作出。

[Ultralytics 许可说明](https://www.ultralytics.com/license) · [THOP 源码](https://github.com/ultralytics/thop) · [GNU AGPL v3](https://www.gnu.org/licenses/agpl-3.0.html)

COCO 官方标注使用 CC BY 4.0。图片另受原图权利和 COCO 图片使用条款约束。评测脚本在用户本地生成清单、统计和预览。仓库不分发 COCO 图片、预览合集、官方标注或模型权重。Ultralytics 的 `bus.jpg` 仅作为本地复现资产，获取方式见 [data/README.md](data/README.md)。

[COCO 使用条款](https://cocodataset.org/dataset/termsofuse.htm) · [Ultralytics 示例来源](https://github.com/ultralytics/ultralytics/blob/main/docs/en/quickstart.md)
