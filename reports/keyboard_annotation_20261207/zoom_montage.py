#!/usr/bin/env python3
"""从最终 YOLO 标签生成高倍局部抽检拼图。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

NAMES = ['key_up', 'key_down', 'key_left', 'key_right']
COLORS = [(0, 255, 255), (255, 120, 0), (0, 255, 0), (0, 0, 255)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--tile', type=int, default=420)
    ap.add_argument('--cols', type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for f in [int(x) for x in args.frames.split(',')]:
        img = cv2.imread(str(Path(args.images) / f'keyboard_{f:04d}.png'))
        lab = Path(args.labels) / f'keyboard_{f:04d}.txt'
        rows = []
        for line in lab.read_text().splitlines():
            p = line.split()
            xy = np.array([float(v) for v in p[1:]], np.float32).reshape(4, 2)
            rows.append((int(p[0]), xy * np.array([img.shape[1], img.shape[0]], np.float32)))
        vis = img.copy()
        pts_all = []
        for cls, xy in rows:
            pts_all.append(xy)
            cv2.polylines(vis, [xy.astype(np.int32)], True, COLORS[cls], 1)
            c = xy.mean(0).astype(int)
            cv2.putText(vis, NAMES[cls].replace('key_', ''), tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[cls], 1)
        if pts_all:
            p = np.vstack(pts_all)
            x0, y0 = np.maximum(p.min(0) - 45, 0).astype(int)
            x1, y1 = p.max(0) + 45
            x1 = min(img.shape[1], int(x1)); y1 = min(img.shape[0], int(y1))
            vis = vis[y0:y1, x0:x1]
        h, w = vis.shape[:2]
        sc = args.tile / max(w, h)
        vis = cv2.resize(vis, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((args.tile, args.tile, 3), np.uint8)
        canvas[:vis.shape[0], :vis.shape[1]] = vis
        cv2.putText(canvas, f'{f:04d}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(canvas)
    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * args.tile, cols * args.tile, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * args.tile:r * args.tile + args.tile, c * args.tile:c * args.tile + args.tile] = t
    cv2.imwrite(str(out / 'zoom_montage.png'), sheet)
    print('saved', out / 'zoom_montage.png', sheet.shape)


if __name__ == '__main__':
    main()
