#!/usr/bin/env python3
"""利用刚性布局修复未通过 SAM 校验的键。

用邻近帧中「目标键 - 参考键」的相对位置，按当前帧参考键尺寸缩放后移植。
仅接受尺寸与参考键接近的结果，避免把邻近帧的尺度变化带进来。
"""

import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['key_up', 'key_down', 'key_left', 'key_right']


def size(q):
    q = np.asarray(q, np.float32)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])) / 2
    return (w + h) / 2


def main():
    base = Path('/home/jing/project/Yolo-project/reports/keyboard_annotation_20261207')
    quads = json.load(open(base / 'refined/quads_refined.json'))
    stats = json.load(open(base / 'refined/stats_refined.json'))

    ok = {}
    for s in stats:
        if s.get('ok'):
            ok.setdefault(int(s['frame']), set()).add(s['key'])

    frames = sorted(int(k) for k in quads)
    q = {int(k): {kk: np.asarray(vv, np.float32) for kk, vv in v.items()} for k, v in quads.items()}
    ref_order = ['key_down', 'key_left', 'key_right', 'key_up']

    fixed = 0
    for f in frames:
        valid = ok.get(f, set())
        ref = next((r for r in ref_order if r in valid), None)
        if ref is None:
            continue
        ref_size = size(q[f][ref])
        for name in CLASSES:
            if name in valid or name == ref:
                continue
            best = None
            for dist in range(1, 7):
                for g in (f - dist, f + dist):
                    if g in q and name in ok.get(g, set()) and ref in ok.get(g, set()):
                        best = g
                        break
                if best is not None:
                    break
            if best is None:
                continue
            scale = ref_size / max(size(q[best][ref]), 1e-6)
            delta = (q[best][name] - q[best][ref]) * scale
            cand = q[f][ref] + delta
            # 1u 键帽尺寸应彼此接近
            if not (0.65 * ref_size <= size(cand) <= 1.45 * ref_size):
                continue
            q[f][name] = cand
            fixed += 1

    out = {str(f): {k: v.tolist() for k, v in q[f].items()} for f in frames}
    json.dump(out, open(base / 'refined/quads_final.json', 'w'))
    print('layout-repaired keys', fixed)


if __name__ == '__main__':
    main()
