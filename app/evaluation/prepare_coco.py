import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.evaluation.manifest import Manifest

CLASSES = ("person", "car", "bus", "truck", "bicycle", "motorcycle")
VEHICLES = CLASSES[1:]
QUOTAS = {"low": 2, "medium": 1, "high": 2}
INSTRUCTION = "请统计 person、car、bus、truck、bicycle、motorcycle 六类目标，并描述可见道路场景与潜在风险。"


def complexity(counts):
    total = sum(counts.values())
    if total <= 2:
        return "low"
    if total <= 6 and sum(count > 0 for count in counts.values()) <= 2:
        return "medium"
    return "high"


def select(candidates, exclusions):
    # 先满足稀有类别分层。候选按 COCO ID 排序后使用固定种子打乱。
    rng = random.Random(42)
    pools = {
        (name, tier): sorted(image_id for image_id, counts in candidates.items()
                             if counts[name] > 0 and complexity(counts) == tier)
        for name in CLASSES for tier in QUOTAS
    }
    selected = []
    used = set()
    slots = sorted(pools, key=lambda key: (len(pools[key]), CLASSES.index(key[0]), key[1]))
    for name, tier in slots:
        pool = pools[(name, tier)].copy()
        rng.shuffle(pool)
        available = [image_id for image_id in pool if image_id not in used and image_id not in exclusions]
        if len(available) < QUOTAS[tier]:
            raise ValueError(f"分层样本不足：{name}/{tier}")
        for image_id in available[:QUOTAS[tier]]:
            used.add(image_id)
            selected.append((image_id, name, tier))
    return sorted(selected, key=lambda row: (CLASSES.index(row[1]), list(QUOTAS).index(row[2]), row[0]))


def validate_images(images, image_dir):
    expected = {entry["file_name"] for entry in images.values()}
    present = {path.name for path in image_dir.glob("*.jpg") if path.is_file()}
    if len(images) != 5000 or len(expected) != 5000 or expected != present:
        raise ValueError(f"验证集文件不完整：标注={len(images)}，缺失={len(expected - present)}，多余={len(present - expected)}。")
    for entry in images.values():
        name = entry["file_name"]
        if Path(name).name != name:
            raise ValueError(f"非法图像文件名：{name}")
        with Image.open(image_dir / name, formats=["JPEG"]) as image:
            if image.size != (entry["width"], entry["height"]):
                raise ValueError(f"图片尺寸与标注不符：{name}")
            image.load()


def write_preview(output, rows, image_dir):
    tile_width, tile_height = 250, 205
    sheet = Image.new("RGB", (tile_width * 5, tile_height * 6), "#eef3f0")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for index, row in enumerate(rows):
        left, top = index % 5 * tile_width, index // 5 * tile_height
        with Image.open(image_dir / row["file_name"], formats=["JPEG"]) as original:
            image = original.convert("RGB")
            image.thumbnail((tile_width - 12, 155))
            sheet.paste(image, (left + (tile_width - image.width) // 2, top + 4))
        draw.text((left + 7, top + 162),
                  f'{row["id"]}  |  {row["anchor"]} / {row["complexity"]}', font=font, fill="#173129")
        counts = "  ".join(f"{name}:{n}" for name, n in row["counts"].items() if n)
        draw.text((left + 7, top + 180), counts, font=font, fill="#173129")
    sheet.save(output)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="从本地 COCO val2017 固定抽取交通评测图片")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation_datasets/coco_traffic30"))
    parser.add_argument("--review-exclusions", type=Path,
                        help="原图人工复核排除清单，JSON 对象的键是 COCO 图片 ID")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    annotations = dataset / "annotations_trainval2017/annotations/instances_val2017.json"
    image_dir = dataset / "val2017"
    if (image_dir / "val2017").is_dir() and not any(image_dir.glob("*.jpg")):
        image_dir /= "val2017"
    output = args.output.resolve()
    if output == dataset or dataset in output.parents:
        parser.error("输出目录必须位于原始数据集外。")
    raw = json.loads(annotations.read_text(encoding="utf-8"))
    images = {entry["id"]: entry for entry in raw["images"]}
    if len(images) != len(raw["images"]):
        raise ValueError("官方标注存在重复图片 ID。")
    validate_images(images, image_dir)
    categories = {entry["id"]: entry["name"] for entry in raw["categories"]}
    if not set(CLASSES).issubset(categories.values()):
        raise ValueError("标注缺少指定交通类别。")
    counts = {image_id: Counter() for image_id in images}
    crowded = set()
    annotation_ids = set()
    for annotation in raw["annotations"]:
        image_id = annotation["image_id"]
        name = categories[annotation["category_id"]]
        if image_id not in images or annotation["id"] in annotation_ids:
            raise ValueError("标注包含无效图片引用或重复实例 ID。")
        annotation_ids.add(annotation["id"])
        if name not in CLASSES:
            continue
        if annotation["iscrowd"]:
            crowded.add(image_id)
        else:
            counts[image_id][name] += 1

    # 用至少一种指定车辆的标注作为交通场景代理，人群标签排除适用于全部六类。
    traffic = {image_id for image_id, values in counts.items() if any(values[name] for name in VEHICLES)}
    traffic.update(annotation["image_id"] for annotation in raw["annotations"]
                   if annotation["iscrowd"] and categories[annotation["category_id"]] in VEHICLES)
    candidates = {image_id: {name: counts[image_id][name] for name in CLASSES}
                  for image_id in sorted(traffic - crowded)}
    exclusions = {}
    if args.review_exclusions:
        exclusions = {int(key): reason for key, reason in
                      json.loads(args.review_exclusions.read_text(encoding="utf-8")).items()}
        if not exclusions.keys() <= candidates.keys():
            raise ValueError("人工复核清单包含非候选图片。")
    selections = select(candidates, exclusions)
    rows, samples = [], []
    for image_id, anchor, tier in selections:
        file_name = images[image_id]["file_name"]
        values = candidates[image_id]
        sample_id = Path(file_name).stem
        samples.append({"id": sample_id, "image": str(image_dir / file_name), "instruction": INSTRUCTION,
                        "classes": list(CLASSES), "ground_truth": values})
        rows.append({"id": sample_id, "coco_image_id": image_id, "file_name": file_name,
                     "anchor": anchor, "complexity": tier, "counts": values})
    manifest = Manifest.model_validate({"samples": samples})
    summary = {
        "seed": 42, "source": str(annotations), "images_fully_decoded": len(images),
        "annotation_instances": len(annotation_ids), "traffic_candidates_before_exclusion": len(traffic),
        "excluded_traffic_crowd": len(traffic & crowded),
        "review_exclusions": exclusions, "eligible_images": len(candidates) - len(exclusions),
        "selected": len(rows), "complexity_distribution": dict(Counter(row["complexity"] for row in rows)),
        "anchor_distribution": dict(Counter(row["anchor"] for row in rows)),
        "category_distribution": {
            name: {"images_present": sum(row["counts"][name] > 0 for row in rows),
                   "instances": sum(row["counts"][name] for row in rows),
                   "count_histogram": dict(sorted(Counter(row["counts"][name] for row in rows).items()))}
            for name in CLASSES
        },
        "count_cells": len(rows) * len(CLASSES),
        "nonzero_truth_cells": sum(count > 0 for row in rows for count in row["counts"].values()),
        "samples": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", manifest.model_dump(mode="json", exclude_defaults=True))
    write_json(output / "statistics.json", summary)
    write_preview(output / "preview.jpg", rows, image_dir)
    print(output)


if __name__ == "__main__":
    main()
