#!/usr/bin/env python3
"""基于已有四边形先验，用 SAM2 并行做逐帧位置/尺寸校正。

- 大键帽用 box prompt，小键帽用最亮图例点做 point prompt；
- 每个键独立做位置校正，同一帧多键一致时取中位尺寸比例做缩放校正；
- 分片运行: --shard i --num-shards N，输出 refined/shard_i.json。
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from track_annotate import (bright_point, check_mask, quad_metrics, sam_encode,
                            sam_prompt_box, sam_prompt_point)

CLASSES = ['key_up', 'key_down', 'key_left', 'key_right']


def mask_quad(ann):
    ys, xs = np.nonzero(ann.mask)
    ys = ys + ann.bounding_box.ymin
    xs = xs + ann.bounding_box.xmin
    rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return cv2.boxPoints(rect).astype(np.float32)


def process_frame(img, quads, emb):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    out = {k: np.asarray(v, np.float32).copy() for k, v in quads.items()}
    masks = {}
    shifts = {}
    stats = []
    for name in CLASSES:
        q = out[name]
        cx, cy = q.mean(0)
        if not (0 <= cx < w_img and 0 <= cy < h_img):
            continue
        w, h, area = quad_metrics(q)
        if w < 6 or h < 6 or area < 30:
            continue
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        vis_x = max(0, min(x1, w_img) - max(x0, 0))
        vis_y = max(0, min(y1, h_img) - max(y0, 0))
        if vis_x * vis_y < 0.4 * max(1.0, (x1 - x0) * (y1 - y0)):
            continue
        info = None
        shift = None
        ann = None
        if min(w, h) >= 22:
            pad = 0.10 * min(w, h)
            ann = sam_prompt_box(emb, [[x0 + pad, y0 + pad], [x1 - pad, y1 - pad]])
            if ann is not None:
                ok, shift, info = check_mask(ann, q, 'box')
                if not ok:
                    ann = None
                    shift = None
        if ann is None:
            pt, _ = bright_point(gray, q)
            if pt is not None:
                ann = sam_prompt_point(emb, pt)
                if ann is not None:
                    ok, shift, info = check_mask(ann, q, 'point')
                    if not ok:
                        ann = None
                        shift = None
        if info is not None:
            stats.append(dict(key=name, **info))
        if ann is not None and shift is not None:
            mq = mask_quad(ann)
            mw, mh, marea = quad_metrics(mq)
            # 尺寸需与先验接近，避免分割到相邻键或整块键盘
            if 0.55 <= mw / max(w, 1e-6) <= 1.7 and 0.55 <= mh / max(h, 1e-6) <= 1.7:
                masks[name] = mq
                shifts[name] = shift
    return out, masks, shifts, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--quads', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, required=True)
    ap.add_argument('--num-shards', type=int, required=True)
    args = ap.parse_args()

    quads_all = json.load(open(args.quads))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(int(k) for k in quads_all)
    my_frames = [f for f in frames if f % args.num_shards == args.shard]

    result = {}
    all_stats = []
    for n, f in enumerate(my_frames):
        img = cv2.imread(str(Path(args.images) / f'keyboard_{f:04d}.png'))
        emb = sam_encode(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        q = {k: np.float32(v) for k, v in quads_all[str(f)].items()}
        out, masks, shifts, stats = process_frame(img, q, emb)

        # 无效键用有效键的中位平移兜底
        if len(shifts) >= 2:
            med = np.median(np.stack(list(shifts.values())), axis=0)
        elif shifts:
            med = next(iter(shifts.values()))
        else:
            med = np.zeros(2, np.float32)

        final = {}
        for name in CLASSES:
            if name in masks:
                final[name] = masks[name].tolist()
            else:
                final[name] = (out[name] + med).tolist()
        result[str(f)] = final
        for s in stats:
            s['frame'] = f
            all_stats.append(s)
        if (n + 1) % 25 == 0:
            print(f'shard {args.shard}: {n + 1}/{len(my_frames)}', flush=True)
            json.dump(result, open(out_dir / f'shard_{args.shard}.json', 'w'))

    json.dump(result, open(out_dir / f'shard_{args.shard}.json', 'w'))
    json.dump(all_stats, open(out_dir / f'stats_{args.shard}.json', 'w'))
    print('shard done', args.shard, len(result))


if __name__ == '__main__':
    main()
