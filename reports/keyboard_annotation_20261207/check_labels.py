#!/usr/bin/env python3
"""检查 YOLO-OBB 标签：统计、格式校验、可视化抽检。"""

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ['key_up', 'key_down', 'key_left', 'key_right']
COLORS = [(0, 255, 255), (255, 120, 0), (0, 255, 0), (0, 0, 255)]


def read_label(p):
    rows = []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) != 9:
            raise ValueError(f'{p}: 坐标个数错误 {len(parts)}')
        cls = int(parts[0])
        xy = np.array([float(v) for v in parts[1:]], np.float32).reshape(4, 2)
        if cls not in range(4):
            raise ValueError(f'{p}: 类别越界 {cls}')
        rows.append((cls, xy))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=25)
    args = ap.parse_args()

    img_dir = Path(args.images)
    lab_dir = Path(args.labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(lab_dir.glob('*.txt'))
    counts = collections.Counter()
    n_empty = 0
    n_keys = collections.Counter()
    tile_imgs = []
    for i, p in enumerate(files):
        name = p.stem
        img = cv2.imread(str(img_dir / f'{name}.png'))
        if img is None:
            print('缺少图片', name)
            continue
        try:
            rows = read_label(p)
        except ValueError as e:
            print('标签错误', e)
            continue
        if not rows:
            n_empty += 1
        for cls, xy in rows:
            counts[NAMES[cls]] += 1
            n_keys[len(rows)] += 1
        if i % args.every:
            continue
        vis = img.copy()
        for cls, xy in rows:
            pix = xy * np.array([img.shape[1], img.shape[0]], np.float32)
            cv2.polylines(vis, [pix.astype(np.int32)], True, COLORS[cls], 2)
            c = pix.mean(0).astype(int)
            cv2.putText(vis, NAMES[cls], tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[cls], 1)
        cv2.putText(vis, f'{name} n={len(rows)}', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        tile_imgs.append(vis)

    print('label files', len(files), 'empty', n_empty, 'counts', dict(counts))
    print('keys per frame', dict(sorted(n_keys.items())))

    # 拼图 4x4
    if tile_imgs:
        w, h = 480, 270
        tiles = [cv2.resize(t, (w, h)) for t in tile_imgs]
        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
        for j, t in enumerate(tiles):
            r, c = divmod(j, cols)
            sheet[r * h:r * h + h, c * w:c * w + w] = t
        cv2.imwrite(str(out / 'labels_montage.png'), sheet)
        print('montage', sheet.shape, '->', out / 'labels_montage.png')

    summary = dict(files=len(files), empty=n_empty, counts=dict(counts))
    (out / 'label_stats.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
