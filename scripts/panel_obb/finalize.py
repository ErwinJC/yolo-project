#!/usr/bin/env python3
"""审核面板标签并建立带时间隔离区的训练、验证、测试划分。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml


def finalize(root: Path, review: Path):
    """检查配对、类别、四点边界和哈希；每个原始帧仅属于一个集合。"""
    manifest = json.loads((root / "manifest.json").read_text())
    annotations = json.loads((root / "annotation_records.json").read_text())
    approval = json.loads(review.read_text())
    if approval.get("reviewed_images") != 200 or approval.get("status") != "accepted":
        raise ValueError("需要先完成 200 张逐图目视检查")
    frames = manifest["frames"]
    if len(frames) != 200 or len(annotations["records"]) != 200:
        raise ValueError("图像或标注数量不是 200")
    hashes, frame_indices = set(), set()
    split_names = {"train": [], "val": [], "test": [], "guard": []}
    for index, frame in enumerate(frames, 1):
        path = root / "images/all" / frame["image"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != frame["sha256"]:
            raise ValueError(f"图片内容已变化：{path}")
        if frame["sha256"] in hashes or frame["frame_index"] in frame_indices:
            raise ValueError(f"重复帧：{path}")
        hashes.add(frame["sha256"])
        frame_indices.add(frame["frame_index"])
        label_path = root / "labels/all" / f"{path.stem}.txt"
        values = np.array(label_path.read_text().split(), dtype=float)
        if values.size != 9 or values[0] != 0 or not np.isfinite(values).all():
            raise ValueError(f"标签必须为一个 control_panel 四边形：{label_path}")
        points = values[1:].reshape(4, 2).astype(np.float32)
        if np.any(points < 0) or np.any(points > 1):
            raise ValueError(f"归一化坐标越界：{label_path}")
        if not cv2.isContourConvex(points) or cv2.contourArea(points) < .01:
            raise ValueError(f"四边形无效或过小：{label_path}")
        # 不随机打散相邻帧；边界各留 10 张隔离图，减少直接近邻泄漏。
        split = ("train" if index <= 130 else "guard" if index <= 140
                 else "val" if index <= 165 else "guard" if index <= 175 else "test")
        split_names[split].append(frame["image"])
        if split == "guard":
            continue
        for kind, source in [("images", path), ("labels", label_path)]:
            target = root / kind / split / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError(f"拒绝覆盖：{target}")
            os.link(source, target)
    configuration = {"path": str(root.resolve()), "train": "images/train",
                     "val": "images/val", "test": "images/test",
                     "names": {0: "control_panel"}}
    (root / "data.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False))
    audit = {"status": "passed", "images": len(frames), "labels": len(frames),
             "classes": {0: "control_panel"}, "duplicates": 0,
             "split_counts": {k: len(v) for k, v in split_names.items()},
             "splits": split_names, "split_method": "contiguous_time_blocks_with_10_frame_guards",
             "independent_scene_validation": False,
             "limitation": "Single 11.37-second video. Temporal guards reduce immediate adjacency only; scene and appearance remain correlated.",
             "visual_review": approval}
    (root / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "splits"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/panel_obb_200"))
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.data, args.review)


if __name__ == "__main__":
    main()
