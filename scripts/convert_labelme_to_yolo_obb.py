#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Labelme JSON 转 Ultralytics YOLO-OBB (旋转框) 格式转换工具
----------------------------------------------------------------------
功能特点:
1. 读取 Labelme 标注的 Polygon(多边形) 或 Rectangle(水平矩形)
2. 利用 cv2.minAreaRect 智能提取最小外接旋转矩形 (4 个有序顶点)
3. 坐标归一化到 0~1，生成标准 YOLO-OBB 格式: <class_id> x1 y1 x2 y2 x3 y3 x4 y4
4. 自动生成可视化校验图 (vis_labels/)，方便一眼核对旋转框贴合质量
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2

# 类别映射字典
DEFAULT_CLASS_MAP = {
    'insulation_rod': 0,
    '杆子': 0,
    '杆': 0,
    '绝缘杆': 0,
    'rod': 0,
    'support_rack': 1,
    '支架': 1,
    'rack': 1
}


def polygon_to_obb_points(points):
    """
    将 Labelme 点集转换为有序的 4 顶点最小外接旋转矩形
    返回: np.ndarray shape (4, 2)
    """
    pts = np.array(points, dtype=np.float32)

    # 如果正好是 4 个点且用户按顺序点了四边形
    if len(pts) == 4:
        # 直接使用 minAreaRect 获得最规整的旋转矩形，消除人手轻微歪斜
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
    elif len(pts) == 2:
        # 普通两点水平矩形
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        box = np.array([
            [min(x1, x2), min(y1, y2)],
            [max(x1, x2), min(y1, y2)],
            [max(x1, x2), max(y1, y2)],
            [min(x1, x2), max(y1, y2)]
        ], dtype=np.float32)
    else:
        # 任意多边形，求其最小外接旋转矩形
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)

    return box


def convert_labelme_json(json_path, img_dir, label_dir, vis_dir, class_map):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 对应的图像文件名
    image_filename = data.get('imagePath', '')
    if not image_filename or not os.path.exists(os.path.join(img_dir, os.path.basename(image_filename))):
        base = os.path.splitext(os.path.basename(json_path))[0]
        # 尝试常见后缀
        for ext in ['.jpg', '.png', '.jpeg']:
            if os.path.exists(os.path.join(img_dir, base + ext)):
                image_filename = base + ext
                break

    img_path = os.path.join(img_dir, os.path.basename(image_filename))
    if not os.path.exists(img_path):
        print(f"[警告] 找不到对应图片: {img_path}，跳过此文件。")
        return 0

    img = cv2.imread(img_path)
    img_h, img_w = img.shape[:2]

    txt_lines = []
    vis_img = img.copy()

    for shape in data.get('shapes', []):
        label = shape.get('label', '').strip().lower()
        if label not in class_map:
            # 兼容下划线或前缀匹配
            matched = False
            for k, v in class_map.items():
                if k in label or label in k:
                    class_id = v
                    matched = True
                    break
            if not matched:
                print(f"[提示] 未知类别 '{label}'，跳过。可在 class_map 中添加。")
                continue
        else:
            class_id = class_map[label]

        points = shape.get('points', [])
        if len(points) < 2:
            continue

        # 转换为 4 顶点旋转框
        box = polygon_to_obb_points(points)

        # 坐标归一化到 0~1
        norm_coords = []
        for pt in box:
            nx = np.clip(pt[0] / img_w, 0.0, 1.0)
            ny = np.clip(pt[1] / img_h, 0.0, 1.0)
            norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

        # YOLO-OBB: class_id x1 y1 x2 y2 x3 y3 x4 y4
        line_str = f"{class_id} " + " ".join(norm_coords)
        txt_lines.append(line_str)

        # 绘制校验图
        int_box = box.astype(np.int32)
        cv2.polylines(vis_img, [int_box], isClosed=True, color=(0, 255, 0), thickness=2)
        cv2.putText(vis_img, f"{label} (ID:{class_id})", (int_box[0][0], max(20, int_box[0][1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # 写入 YOLO-OBB txt
    base_name = os.path.splitext(os.path.basename(json_path))[0]
    out_txt_path = os.path.join(label_dir, f"{base_name}.txt")
    with open(out_txt_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(txt_lines) + "\n")

    # 保存校验预览图
    if vis_dir:
        vis_out = os.path.join(vis_dir, f"{base_name}_vis.jpg")
        cv2.imwrite(vis_out, vis_img)

    return len(txt_lines)


def main():
    parser = argparse.ArgumentParser(description="Labelme 标注转 YOLO-OBB 格式")
    parser.add_argument('--json_dir', type=str, default='dataset/raw_100/images',
                        help="包含 Labelme .json 标注文件的目录 (默认与图片同目录)")
    parser.add_argument('--img_dir', type=str, default='dataset/raw_100/images',
                        help="图片所在目录")
    parser.add_argument('--label_dir', type=str, default='dataset/raw_100/labels',
                        help="输出 YOLO-OBB .txt 标签的目录")
    parser.add_argument('--vis_dir', type=str, default='dataset/raw_100/vis_check',
                        help="输出旋转框可视化校验图的目录")
    args = parser.parse_args()

    os.makedirs(args.label_dir, exist_ok=True)
    if args.vis_dir:
        os.makedirs(args.vis_dir, exist_ok=True)

    # 扫描 json 文件
    json_files = [f for f in os.listdir(args.json_dir) if f.endswith('.json') and not f.startswith('camera_')]
    if not json_files:
        print(f"[提示] 在 {args.json_dir} 中未找到 Labelme .json 标注文件！")
        print("请先使用 labelme 打开图片完成标注并保存。")
        return

    print("=" * 60)
    print("开始转换 Labelme JSON 为 YOLO-OBB 旋转框格式...")
    print(f"输入 JSON 目录: {args.json_dir} (共 {len(json_files)} 个标注文件)")
    print(f"输出 TXT 目录: {args.label_dir}")
    print(f"可视化校验图: {args.vis_dir}")
    print("=" * 60)

    total_boxes = 0
    success_count = 0
    for jf in sorted(json_files):
        json_path = os.path.join(args.json_dir, jf)
        boxes_num = convert_labelme_json(
            json_path,
            args.img_dir,
            args.label_dir,
            args.vis_dir,
            DEFAULT_CLASS_MAP
        )
        total_boxes += boxes_num
        success_count += 1
        print(f"[{success_count}/{len(json_files)}] {jf} -> 成功转换 {boxes_num} 个旋转框目标")

    print("=" * 60)
    print(f"转换全部完成！共处理 {success_count} 张图片，累计生成 {total_boxes} 个绝缘杆 OBB 旋转框。")
    print(f"您可以查看 {args.vis_dir} 目录下的预览图快速核对！")
    print("=" * 60)


if __name__ == '__main__':
    main()
