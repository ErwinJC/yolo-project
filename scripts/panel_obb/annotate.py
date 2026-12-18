#!/usr/bin/env python3
"""用经过目视选定的平面四角传播面板标签，并输出逐图质检预览。"""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np


def visible_quad(points: np.ndarray, width: int, height: int):
    """截取可见面板；若截边后多于四角，选面积最大的四边形。

    YOLO OBB 的输入是四点，内部再拟合旋转矩形。保留精确可见多边形
    到 LabelMe，避免把画面外推断的部分当作可见标注。
    """
    canvas = np.float32([[0, 0], [width - 1, 0],
                         [width - 1, height - 1], [0, height - 1]])
    _, intersection = cv2.intersectConvexConvex(points.astype(np.float32), canvas)
    if intersection is None:
        raise ValueError("面板不在画面内")
    polygon = cv2.convexHull(intersection).reshape(-1, 2)
    if len(polygon) < 4:
        raise ValueError("可见面板不足四点，需单独复核")
    choices = [polygon[list(indices)] for indices in itertools.combinations(range(len(polygon)), 4)]
    quad = max(choices, key=lambda q: abs(cv2.contourArea(q)))
    coverage = abs(cv2.contourArea(quad)) / abs(cv2.contourArea(polygon))
    return quad, polygon, float(coverage)


def features(image, sift, quad=None):
    """只用面板下部的平面纹理估计位姿，排除高出面板的警灯。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = None
    if quad is not None:
        q = np.asarray(quad, np.float32)
        lower = np.array([q[0] * .64 + q[3] * .36,
                          q[1] * .64 + q[2] * .36, q[2], q[3]])
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, lower.astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    return sift.detectAndCompute(gray, mask)


def project(anchor, target_features, matcher):
    """SIFT 匹配 + RANSAC 单应矩阵；返回四角与实际匹配质量。"""
    source_keypoints, source_descriptors = anchor["features"]
    target_keypoints, target_descriptors = target_features
    if target_descriptors is None or source_descriptors is None:
        raise ValueError("没有足够纹理")
    pairs = matcher.knnMatch(source_descriptors, target_descriptors, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    if len(good) < 20:
        raise ValueError(f"有效匹配不足：{len(good)}")
    source = np.float32([source_keypoints[m.queryIdx].pt for m in good])
    target = np.float32([target_keypoints[m.trainIdx].pt for m in good])
    matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 2.5)
    inliers = mask.ravel().astype(bool) if mask is not None else np.zeros(len(good), bool)
    if matrix is None or inliers.sum() < 20 or inliers.mean() < .4:
        raise ValueError(f"单应估计质量不足：inliers={inliers.sum()}/{len(good)}")
    projected = cv2.perspectiveTransform(source[None], matrix)[0]
    error = np.linalg.norm(projected - target, axis=1)[inliers]
    quad = cv2.perspectiveTransform(anchor["quad"][None], matrix)[0]
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        raise ValueError("四角几何无效")
    return quad, {"matches": len(good), "inliers": int(inliers.sum()),
                  "inlier_ratio": float(inliers.mean()),
                  "median_reprojection_px_at_1280": float(np.median(error))}


def annotate(root: Path, anchor_file: Path, report: Path):
    """输出 YOLO 四点、可编辑 LabelMe、匹配记录和 8 张逐图预览拼图。"""
    if (root / "labels/all").exists():
        raise ValueError("标签目录已存在，拒绝覆盖")
    cv2.setNumThreads(4)
    sift = cv2.SIFT_create(nfeatures=3500)
    matcher = cv2.BFMatcher()
    specification = json.loads(anchor_file.read_text())
    anchors = []
    for item in specification["anchors"]:
        image = cv2.imread(str(root / "images/all" / item["image"]))
        small = cv2.resize(image, (1280, 720))
        quad = np.float32(item["corners_at_1280x720"])
        anchors.append({"image": item["image"], "quad": quad,
                        "index": int(Path(item["image"]).stem.split("_")[-1]),
                        "features": features(small, sift, quad)})
    for name in ["labels/all", "labelme", "previews"]:
        (root / name).mkdir(parents=True)
    report.mkdir(parents=True, exist_ok=True)
    records, tiles = [], []
    images = sorted((root / "images/all").glob("*.jpg"))
    for index, path in enumerate(images, 1):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        small = cv2.resize(image, (1280, 720))
        own_anchor = next((a for a in anchors if a["image"] == path.name), None)
        if own_anchor:
            quad_small = own_anchor["quad"]
            metrics = {"source": "visually_selected_anchor", "anchor": path.name}
        else:
            target_features = features(small, sift)
            candidates = []
            for anchor in sorted(anchors, key=lambda a: abs(a["index"] - index))[:2]:
                try:
                    q, quality = project(anchor, target_features, matcher)
                    candidates.append((q, quality, anchor))
                except ValueError:
                    continue
            if not candidates:
                raise ValueError(f"{path.name} 匹配失败，需增加参考帧")
            quad_small, metrics, anchor = max(candidates, key=lambda c: c[1]["inliers"])
            metrics.update(source="SIFT_RANSAC_direct_anchor", anchor=anchor["image"])
            if len(candidates) == 2:
                metrics["cross_anchor_corner_disagreement_px"] = float(
                    np.linalg.norm(candidates[0][0] - candidates[1][0], axis=1).mean())
        full_quad = quad_small * np.float32([w / 1280, h / 720])
        label_quad, polygon, coverage = visible_quad(full_quad, w, h)
        norm = label_quad / np.float32([w, h])
        if np.any(norm < -1e-6) or np.any(norm > 1):
            raise ValueError(f"归一化越界：{path.name}")
        (root / "labels/all" / f"{path.stem}.txt").write_text(
            "0 " + " ".join(f"{v:.8f}" for v in norm.ravel()) + "\n")
        labelme = {"version": "5.5.0", "flags": {}, "shapes": [{
            "label": "control_panel", "points": polygon.tolist(), "group_id": None,
            "shape_type": "polygon", "flags": {}, "description": "visible operating face"}],
            "imagePath": f"../images/all/{path.name}", "imageData": None,
            "imageHeight": h, "imageWidth": w}
        (root / "labelme" / f"{path.stem}.json").write_text(
            json.dumps(labelme, ensure_ascii=False, indent=2) + "\n")
        is_partial = bool(np.any(full_quad < 0) or np.any(full_quad[:, 0] >= w)
                          or np.any(full_quad[:, 1] >= h))
        record = {"image": path.name, "full_plane_corners": full_quad.tolist(),
                  "visible_polygon": polygon.tolist(), "yolo_quad": label_quad.tolist(),
                  "visible_polygon_area_coverage": coverage, "partial": is_partial, **metrics}
        records.append(record)
        # 青色是可见面板边界，绿色是训练时拟合得到的旋转矩形。
        preview = small.copy()
        visible_small = polygon * np.float32([1280 / w, 720 / h])
        obb = cv2.boxPoints(cv2.minAreaRect(label_quad.astype(np.float32)))
        obb *= np.float32([1280 / w, 720 / h])
        cv2.polylines(preview, [visible_small.astype(np.int32)], True, (255, 255, 0), 2)
        cv2.polylines(preview, [obb.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(preview, f"{index:03d} control_panel {'partial' if is_partial else 'full'}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
        cv2.imwrite(str(root / "previews" / path.name), preview)
        tile = cv2.resize(preview, (512, 288))
        tiles.append(tile)
        if index % 25 == 0 or index == len(images):
            while len(tiles) % 5:
                tiles.append(np.zeros((288, 512, 3), np.uint8))
            montage = np.vstack([np.hstack(tiles[j:j + 5]) for j in range(0, len(tiles), 5)])
            cv2.imwrite(str(report / f"labels_{index - len(tiles) + 1:03d}_{index:03d}.jpg"), montage)
            tiles = []
            print(f"标注 {index}/{len(images)}", flush=True)
    (root / "annotation_records.json").write_text(
        json.dumps({"method": specification, "records": records,
                    "visual_review": "pending"}, ensure_ascii=False, indent=2) + "\n")
    print(f"已生成 {len(records)} 份标签；仍需逐图目视检查。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/panel_obb_200"))
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/panel_obb_20261211/annotation_qa"))
    args = parser.parse_args()
    annotate(args.data, args.anchors, args.report)


if __name__ == "__main__":
    main()
