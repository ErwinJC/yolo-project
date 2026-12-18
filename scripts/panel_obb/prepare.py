#!/usr/bin/env python3
"""从面板视频均匀抽帧，保留原始分辨率及可追溯的帧清单。"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def extract(video: Path, output: Path, count: int) -> None:
    """顺序解码并保存不同原始帧；拒绝覆盖已有数据。"""
    if not video.is_file():
        raise ValueError(f"视频不存在：{video}")
    if output.exists():
        raise ValueError(f"输出目录已存在：{output}")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"无法解码：{video}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if count < 1 or count > total or fps <= 0:
        capture.release()
        raise ValueError(f"数量或帧率无效：count={count}, total={total}, fps={fps}")
    # 按原始帧号抽取，不补帧；完整覆盖视频起止及中间视角。
    indices = np.linspace(0, total - 1, count).round().astype(int).tolist()
    selected = set(indices)
    (output / "images/all").mkdir(parents=True)
    records = []
    try:
        for frame_index in range(total):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"第 {frame_index} 帧解码失败，停止抽帧")
            if frame_index not in selected:
                continue
            name = f"panel_{len(records) + 1:04d}.jpg"
            target = output / "images/all" / name
            if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"无法保存：{target}")
            gray = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2GRAY)
            records.append({
                "image": name, "frame_index": frame_index,
                "timestamp_seconds": frame_index / fps,
                "width": frame.shape[1], "height": frame.shape[0],
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "sharpness_laplacian_960": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            })
    finally:
        capture.release()
    if len(records) != count:
        raise ValueError(f"抽帧数量错误：{len(records)} != {count}")
    manifest = {
        "source_video": str(video.resolve()),
        "source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "reported_frames": total, "fps": fps, "count": len(records),
        "sampling": "uniform_original_frame_indices",
        "class_names": {0: "control_panel"},
        "scene_count": 1, "independent_scene_validation": False,
        "frames": records,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"抽帧完成：{len(records)} 张，{output.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dataset/panel_obb_200"))
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    extract(args.video, args.output, args.count)


if __name__ == "__main__":
    main()
