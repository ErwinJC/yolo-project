#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = {'key_up': (0, 255, 255), 'key_down': (255, 120, 0),
          'key_left': (0, 255, 0), 'key_right': (0, 0, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quads', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', default='')
    ap.add_argument('--step', type=int, default=0)
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()

    q = json.load(open(args.quads))
    names = sorted(q)
    if names and names[0].isdigit():
        q = {f'keyboard_{int(k):04d}': v for k, v in q.items()}
        names = sorted(q)
    if args.frames:
        want = [int(x) for x in args.frames.split(',')]
        names = [n for n in names if int(n.split('_')[-1]) in want]
    elif args.step:
        names = names[::args.step]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        img = cv2.imread(str(Path(args.images) / f'{name}.png'))
        if img is None:
            continue
        vis = img.copy()
        for k, pts in q[name].items():
            pts = np.asarray(pts, np.float32)
            cv2.polylines(vis, [pts.astype(np.int32)], True, COLORS[k], 2)
            c = pts.mean(0).astype(int)
            cv2.putText(vis, k.replace('key_', ''), tuple(c - (14, 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[k], 1)
        if not args.full:
            p = np.vstack([np.asarray(v) for v in q[name].values()])
            x0, y0 = np.maximum(p.min(0) - 40, 0).astype(int)
            x1, y1 = p.max(0) + 40
            x1 = min(img.shape[1], int(x1)); y1 = min(img.shape[0], int(y1))
            vis = vis[y0:y1, x0:x1]
            vis = cv2.resize(vis, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(out / f'{name}.png'), vis)


if __name__ == '__main__':
    main()
