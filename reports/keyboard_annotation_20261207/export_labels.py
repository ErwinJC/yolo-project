#!/usr/bin/env python3
"""把追踪得到的键帽四边形导出为 YOLO-OBB 标签。"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['key_up', 'key_down', 'key_left', 'key_right']
NAMES = {0: 'key_up', 1: 'key_down', 2: 'key_left', 3: 'key_right'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quads', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pilot-images', default=None)
    ap.add_argument('--pilot-labels', default=None)
    ap.add_argument('--min-area', type=float, default=25.0)
    args = ap.parse_args()

    quads = json.load(open(args.quads))
    if quads and next(iter(quads)).isdigit():
        quads = {f'keyboard_{int(k):04d}': v for k, v in quads.items()}
    img_dir = Path(args.images)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    counts = {c: 0 for c in CLASSES}
    frames_with = 0
    total = 0
    for name, q in sorted(quads.items()):
        img_path = img_dir / f'{name}.png'
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print('missing image', img_path)
            continue
        h, w = img.shape
        lines = []
        any_box = False
        for cls_name in CLASSES:
            if cls_name not in q:
                continue
            pts = np.asarray(q[cls_name], np.float32)
            # 只保留完全在画面内的键帽，避免归一化坐标越界
            if np.any(pts[:, 0] < 0) or np.any(pts[:, 0] > w - 1) or np.any(pts[:, 1] < 0) or np.any(pts[:, 1] > h - 1):
                continue
            area = abs(cv2.contourArea(pts.reshape(-1, 1, 2)))
            if area < args.min_area:
                continue
            # 保持顺时针/一致性仅作为多边形输出
            norm = pts / np.array([w, h], np.float32)
            coords = ' '.join(f'{v:.6f}' for v in norm.reshape(-1))
            lines.append(f'{CLASSES.index(cls_name)} {coords}')
            counts[cls_name] += 1
            any_box = True
        (out / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        total += 1
        if any_box:
            frames_with += 1

    print('frames', total, 'with labels', frames_with, 'counts', counts)

    if args.pilot_images and args.pilot_labels:
        pilot_dir = Path(args.pilot_images)
        label_dir = Path(args.pilot_labels)
        label_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for p in sorted(pilot_dir.glob('*.png')):
            src = out / f'{p.stem}.txt'
            if src.exists():
                shutil.copyfile(src, label_dir / src.name)
                copied += 1
        print('pilot labels copied', copied, '->', label_dir)


if __name__ == '__main__':
    main()
