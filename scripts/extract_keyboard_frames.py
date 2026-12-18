#!/usr/bin/env python3
"""按帧序号均匀采样键盘视频，生成待标注的训练图片。"""

import argparse
from pathlib import Path
import tempfile

import cv2


def extract_frames(video: Path, output: Path, count: int) -> None:
    """顺序解码视频，按均匀分布的帧序号提取指定数量的 PNG。"""
    if output.exists():
        raise ValueError(f"输出目录已存在，请换一个新目录：{output}")
    if not video.is_file():
        raise ValueError(f"视频文件不存在：{video}")

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频：{video}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < count:
            raise ValueError(f"视频报告 {total} 帧，无法提取 {count} 张不同帧。")

        # 按原始帧序号取样，避免补帧，并让样本覆盖整个视频。
        selected = (
            [total // 2] if count == 1
            else [i * (total - 1) // (count - 1) for i in range(count)]
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            staged = Path(temp) / "frames"
            staged.mkdir()
            saved = 0
            for frame_index in range(selected[-1] + 1):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"视频在第 {frame_index + 1} 帧提前结束，抽帧未完成。")
                if frame_index == selected[saved]:
                    name = f"{video.stem}_{saved + 1:04d}.png"
                    if not cv2.imwrite(str(staged / name), frame):
                        raise OSError(f"保存图片失败：{name}")
                    saved += 1
            staged.rename(output)
        print(f"已从 {total} 帧中抽取 {saved} 张 PNG，输出目录为 {output}")
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path, help="输入视频路径")
    parser.add_argument("--output", required=True, type=Path, help="新的训练图片目录")
    parser.add_argument("--count", type=int, default=1000, help="抽取数量，默认 1000")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count 必须大于 0")
    try:
        extract_frames(args.video, args.output, args.count)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
