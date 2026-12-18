#!/usr/bin/env python3
"""对追踪结果做一致性抽查：统计每帧 SAM 校正数量、尺寸跳变、可疑帧。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['key_up', 'key_down', 'key_left', 'key_right']


def quad_size(q):
    q = np.asarray(q, np.float32)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])) / 2
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    data = json.load(open(args.checkpoint))
    quads = data['quads']
    stats = data['stats']
    valid_by_frame = defaultdict(set)
    for s in stats:
        if s.get('status') == 'sam' and s.get('ok'):
            valid_by_frame[int(s['frame'])].add(s['key'])

    frames = sorted(int(k) for k in quads)
    w_img = h_img = None
    suspicious = []
    prev = None
    rows = []
    for f in frames:
        q = quads[str(f)]
        if w_img is None:
            im = cv2.imread(str(Path(args.images) / f'keyboard_{f:04d}.png'))
            h_img, w_img = im.shape[:2]
        visible = {}
        for name in CLASSES:
            pts = np.asarray(q[name], np.float32)
            inside = pts[:, 0].min() >= 0 and pts[:, 0].max() <= w_img - 1 and \
                     pts[:, 1].min() >= 0 and pts[:, 1].max() <= h_img - 1
            if inside:
                w, h = quad_size(pts)
                if w >= 6 and h >= 6:
                    visible[name] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()), w, h)
        n_valid = len(valid_by_frame.get(f, ()))
        row = dict(frame=f, visible=len(visible), sam_valid=n_valid)
        # 相邻帧尺寸跳变
        if prev is not None and prev['frame'] == f - 1:
            for name in CLASSES:
                if name in visible and name in prev['sizes']:
                    w0, h0 = prev['sizes'][name]
                    w1, h1 = visible[name][2], visible[name][3]
                    ratio = max(w1 / max(w0, 1e-6), w0 / max(w1, 1e-6))
                    if ratio > 1.35:
                        row.setdefault('jumps', []).append(dict(key=name, ratio=round(ratio, 2)))
                        suspicious.append(dict(frame=f, key=name, reason='size_jump', ratio=round(ratio, 2)))
        # 长时间无 SAM 校验但有可见键
        if visible and n_valid == 0:
            suspicious.append(dict(frame=f, reason='no_sam_validation', visible=len(visible)))
        row['sizes'] = {k: (v[2], v[3]) for k, v in visible.items()}
        rows.append(row)
        prev = row

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'confidence.json').write_text(json.dumps(dict(rows=[{k: v for k, v in r.items() if k != 'sizes'} for r in rows],
                                                          suspicious=suspicious), ensure_ascii=False, indent=2))
    agg = Counter(r['sam_valid'] for r in rows)
    print('frames', len(rows), 'sam_valid distribution', dict(sorted(agg.items())))
    print('visible-label frames', sum(1 for r in rows if r['visible']), '/', len(rows))
    print('suspicious entries', len(suspicious))


if __name__ == '__main__':
    main()
