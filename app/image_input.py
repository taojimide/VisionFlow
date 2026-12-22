import base64
from pathlib import Path


def image_message(path, instruction):
    path = Path(path)
    # 根据文件签名选择 MIME 类型，避免依赖扩展名。
    with path.open("rb") as image:
        data = image.read(30 * 1024 * 1024 + 1)
    if len(data) > 30 * 1024 * 1024:
        raise ValueError("图片超过脚本的 30 MiB 原始文件大小上限。")
    if data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    else:
        raise ValueError("不支持的图片格式，请使用 JPEG 或 PNG。")
    encoded = base64.b64encode(data).decode("ascii")
    return {"role": "user", "content": [
        {"type": "text", "text": instruction},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ]}
