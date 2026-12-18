#!/usr/bin/env python3
"""标注键盘视频帧中的上下左右方向键键帽 (YOLO-OBB)。

流程:
1. 参考帧上用 SAM2 精确分割四个方向键键帽，得到初始四边形。
2. 相邻帧用 SIFT + RANSAC 估计单应矩阵，把键帽四边形传播到下一帧。
3. 每帧用 SAM2 复核/校正:
   - 键帽较大 (>=22px) 时，用预测框作为 box prompt 分割整个键帽；
   - 键帽较小时，用键帽内最亮图例点作为 point prompt。
   通过尺寸/位置一致性检查后，用分割中心校正传播误差，抑制漂移。
4. 输出四边形 JSON、逐帧日志；另用 export_labels.py 导出 YOLO-OBB 标签。
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['key_up', 'key_down', 'key_left', 'key_right']


def make_sift():
    return cv2.SIFT_create(nfeatures=4000)


def match_homography(gray_a, gray_b, sift, bf, min_inliers=20):
    ka, da = sift.detectAndCompute(gray_a, None)
    kb, db = sift.detectAndCompute(gray_b, None)
    if da is None or db is None:
        return None, 0
    matches = bf.knnMatch(da, db, k=2)
    good = [m for m, n in matches if m.distance < 0.8 * n.distance]
    if len(good) < 12:
        return None, 0
    src = np.float32([ka[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    inliers = int(mask.sum()) if mask is not None else 0
    if H is None or inliers < min_inliers:
        return None, inliers
    if not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-9:
        return None, inliers
    return H, inliers


def quad_metrics(q):
    q = np.asarray(q, np.float32)
    width = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    height = (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])) / 2
    return width, height, float(abs(cv2.contourArea(q.reshape(-1, 1, 2))))


def transform_quads(quads, H):
    return {k: cv2.perspectiveTransform(np.asarray(q, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
            for k, q in quads.items()}


def bright_point(gray, quad):
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.asarray(quad, np.int32)], 255)
    w, h, _ = quad_metrics(quad)
    shrink = max(1, int(min(w, h) * 0.22))
    mask = cv2.erode(mask, np.ones((shrink * 2 + 1, shrink * 2 + 1), np.uint8))
    if mask.sum() == 0:
        return None, 0
    values = cv2.bitwise_and(gray, mask)
    _, mx, _, loc = cv2.minMaxLoc(values)
    return loc, float(mx)


def sam_encode(rgb):
    from osam import apis, types
    return apis.generate(types.GenerateRequest(model='sam2:latest', image=rgb)).image_embedding


def sam_prompt_box(emb, box):
    from osam import apis, types
    resp = apis.generate(types.GenerateRequest(
        model='sam2:latest', image_embedding=emb,
        prompt=types.Prompt(points=np.array(box, float), point_labels=np.array([2, 3]),
                            max_annotations=3)))
    return resp.annotations[0] if resp.annotations else None


def sam_prompt_point(emb, pt):
    from osam import apis, types
    resp = apis.generate(types.GenerateRequest(
        model='sam2:latest', image_embedding=emb,
        prompt=types.Prompt(points=np.array([pt], float), point_labels=np.array([1]),
                            max_annotations=3)))
    return resp.annotations[0] if resp.annotations else None


def check_mask(ann, q, mode):
    bb = ann.bounding_box
    mw = bb.xmax - bb.xmin + 1
    mh = bb.ymax - bb.ymin + 1
    marea = int(ann.mask.sum())
    _, _, qarea = quad_metrics(q)
    bx0, by0 = q.min(0)
    bx1, by1 = q.max(0)
    qw = max(1.0, bx1 - bx0)
    qh = max(1.0, by1 - by0)
    if mode == 'box':
        area_lo, area_hi = 0.55, 1.45
        size_lo, size_hi = 0.72, 1.30
        max_dist = 0.45
    else:
        area_lo, area_hi = 0.35, 1.70
        size_lo, size_hi = 0.55, 1.55
        max_dist = 0.55
    ok = True
    if not (area_lo * qarea <= marea <= area_hi * qarea):
        ok = False
    if not (size_lo <= mw / qw <= size_hi and size_lo <= mh / qh <= size_hi):
        ok = False
    cx, cy = q.mean(0)
    mcx = (bb.xmin + bb.xmax) / 2.0
    mcy = (bb.ymin + bb.ymax) / 2.0
    dist = float(np.hypot(mcx - cx, mcy - cy))
    w, h, _ = quad_metrics(q)
    if dist > max_dist * min(w, h):
        ok = False
    mask = ann.mask
    if (mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()) and marea > 2.5 * qarea:
        ok = False
    info = dict(marea=marea, qarea=int(qarea), mw=mw, mh=mh, qw=float(qw), qh=float(qh),
                dist=dist, mode=mode, ok=bool(ok))
    shift = np.array([mcx - cx, mcy - cy], np.float32) if ok else None
    return ok, shift, info


def refine_with_sam(gray, quads, emb, stats):
    corrected = {k: np.asarray(v, np.float32).copy() for k, v in quads.items()}
    shifts = {}
    h_img, w_img = gray.shape
    for name in CLASSES:
        q = corrected[name]
        cx, cy = q.mean(0)
        if not (0 <= cx < w_img and 0 <= cy < h_img):
            continue
        w, h, area = quad_metrics(q)
        if w < 7 or h < 7 or area < 40:
            continue
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        vis_x = max(0, min(x1, w_img) - max(x0, 0))
        vis_y = max(0, min(y1, h_img) - max(y0, 0))
        if vis_x * vis_y < 0.5 * max(1.0, (x1 - x0) * (y1 - y0)):
            continue
        info = None
        shift = None
        if min(w, h) >= 22:
            pad = 0.10 * min(w, h)
            ann = sam_prompt_box(emb, [[x0 + pad, y0 + pad], [x1 - pad, y1 - pad]])
            if ann is not None:
                ok, shift, info = check_mask(ann, q, 'box')
                if not ok:
                    shift = None
        if shift is None:
            pt, _ = bright_point(gray, q)
            if pt is None:
                continue
            ann = sam_prompt_point(emb, pt)
            if ann is None:
                continue
            ok, shift, info = check_mask(ann, q, 'point')
            if not ok:
                shift = None
        if info is not None:
            stats.append(dict(key=name, **info))
        if shift is not None:
            shifts[name] = shift

    if len(shifts) >= 2:
        med = np.median(np.stack(list(shifts.values())), axis=0)
        for name in CLASSES:
            corrected[name] = corrected[name] + med
    elif shifts:
        for name, d in shifts.items():
            corrected[name] = corrected[name] + d
    return corrected, set(shifts)


def atomic_json(path, obj):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--anchor', required=True)
    ap.add_argument('--anchor-frame', type=int, required=True)
    ap.add_argument('--start', type=int, default=1)
    ap.add_argument('--end', type=int, default=1000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-sam', action='store_true')
    ap.add_argument('--save-every', type=int, default=20)
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args()

    img_dir = Path(args.images)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / 'checkpoint.json'
    anchor = json.load(open(args.anchor))
    anchor_quads = {k: np.float32(v) for k, v in anchor['quads'].items()}

    state = dict(quads={}, stats=[], fwd=None, bwd=None)
    if ckpt_path.exists():
        state = json.load(open(ckpt_path))
        state.setdefault('quads', {})
        state.setdefault('stats', [])
        print(f"resume fwd={state['fwd']['last'] if state.get('fwd') else None} "
              f"bwd={state['bwd']['last'] if state.get('bwd') else None}", flush=True)

    sift = make_sift()
    bf = cv2.BFMatcher()
    processed = 0

    def img_path(i):
        return img_dir / f'keyboard_{i:04d}.png'

    def gray_of(i):
        im = cv2.imread(str(img_path(i)), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(img_path(i))
        return im

    def save_progress():
        atomic_json(ckpt_path, state)
        atomic_json(out / 'quads.json', state['quads'])

    def run_direction(direction):
        nonlocal processed
        key = 'fwd' if direction == 1 else 'bwd'
        st = state.get(key)
        if st is None:
            quads = {k: v.copy() for k, v in anchor_quads.items()}
            last = args.anchor_frame
            prev_gray = gray_of(last)
            state['quads'][str(last)] = {k: v.tolist() for k, v in quads.items()}
            st = dict(last=last, quads={k: v.tolist() for k, v in quads.items()})
            state[key] = st
        else:
            quads = {k: np.float32(v) for k, v in st['quads'].items()}
            last = int(st['last'])
            prev_gray = gray_of(last)

        if direction == 1:
            frames = range(last + 1, args.end + 1)
        else:
            frames = range(last - 1, args.start - 1, -1)

        for i in frames:
            if args.max_frames and processed >= args.max_frames:
                break
            cur_gray = gray_of(i)
            H, inl = match_homography(prev_gray, cur_gray, sift, bf)
            if H is None:
                found = False
                for gap in (2, 3):
                    j = i - direction * gap
                    if not (args.start <= j <= args.end):
                        continue
                    Hg, inlg = match_homography(gray_of(j), cur_gray, sift, bf)
                    if Hg is not None:
                        H, inl, found = Hg, inlg, True
                        break
                if not found:
                    state['stats'].append(dict(frame=i, status='lost', inliers=inl))
                    state['quads'][str(i)] = {k: v.tolist() for k, v in quads.items()}
                    prev_gray = cur_gray
                    st['last'] = i
                    continue
            quads = transform_quads(quads, H)
            valid = set()
            if not args.no_sam:
                img = cv2.imread(str(img_path(i)), cv2.IMREAD_COLOR)
                emb = sam_encode(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                local_stats = []
                quads, valid = refine_with_sam(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), quads, emb, local_stats)
                for s in local_stats:
                    state['stats'].append(dict(frame=i, status='sam', **s))
            state['quads'][str(i)] = {k: v.tolist() for k, v in quads.items()}
            prev_gray = cur_gray
            st['last'] = i
            st['quads'] = {k: v.tolist() for k, v in quads.items()}
            processed += 1
            if processed % 20 == 0:
                print(f'frame {i} ({direction:+d}) inl={inl} valid={len(valid)}', flush=True)
                save_progress()

    run_direction(1)
    run_direction(-1)
    save_progress()
    print('done frames', len(state['quads']), 'processed', processed)


if __name__ == '__main__':
    main()
