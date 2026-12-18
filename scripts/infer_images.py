#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
绝缘杆 YOLO-OBB 离线测试与结果预览工具
----------------------------------------------------------------------
功能特点:
1. 加载刚训练好的 best.pt 模型权重
2. 对采集的图片进行旋转框目标检测 (OBB)
3. 弹出窗口逐张交互预览检测效果 (按空格或任意键下一张，按 Q 退出)
4. 将绘制好绿色旋转框与置信度的图片保存到 runs/predict_vis/ 目录
"""

import os
import sys
import argparse
import numpy as np
import cv2


def main():
    parser = argparse.ArgumentParser(description="YOLO-OBB 离线图像批量检测预览")
    parser.add_argument('--weights', type=str, default='runs/insulation_rod/yolo11n_obb_test/weights/best.pt',
                        help="模型权重路径")
    parser.add_argument('--images', type=str, default='dataset/raw_100/images',
                        help="测试图片目录")
    parser.add_argument('--output', type=str, default='runs/predict_vis',
                        help="检测结果保存目录")
    parser.add_argument('--conf', type=float, default=0.25,
                        help="检测置信度阈值")
    parser.add_argument('--imgsz', type=int, default=1024,
                        help="推理图像分辨率")
    parser.add_argument('--no_show', action='store_true',
                        help="不弹窗，仅将结果保存到目录")
    args = parser.parse_args()

    # 路径容错
    weights_path = args.weights
    if not os.path.exists(weights_path):
        candidates = [
            os.path.join('runs/obb', weights_path),
            'runs/obb/runs/insulation_rod/yolo11n_obb_test/weights/best.pt',
            'runs/insulation_rod/yolo11n_obb_test/weights/best.pt'
        ]
        for c in candidates:
            if os.path.exists(c):
                weights_path = c
                break

    if not os.path.exists(weights_path):
        print(f"[错误] 找不到权重文件: {args.weights}")
        sys.exit(1)

    from ultralytics import YOLO
    import torch

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print("=" * 65)
    print("【绝缘杆 YOLO-OBB 离线图像检测与可视化】")
    print(f"模型权重: {weights_path}")
    print(f"推理设备: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"置信度阈值: {args.conf}")
    print(f"图片目录: {args.images}")
    print(f"输出目录: {args.output}")
    print("操作提示: 弹窗中按 [空格键] 或 [任意键] 切换下一张，按 [Q] 退出")
    print("=" * 65)

    os.makedirs(args.output, exist_ok=True)
    model = YOLO(weights_path)

    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
    img_files = sorted([f for f in os.listdir(args.images) if f.lower().endswith(valid_exts)])

    if not img_files:
        print(f"[错误] 目录中没有图片: {args.images}")
        return

    total_detected = 0
    for idx, fname in enumerate(img_files, 1):
        img_path = os.path.join(args.images, fname)
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        results = model.predict(
            source=frame,
            conf=args.conf,
            imgsz=args.imgsz,
            device=device,
            verbose=False
        )

        res = results[0]
        vis = frame.copy()
        count = 0

        if hasattr(res, 'obb') and res.obb is not None and len(res.obb) > 0:
            boxes = res.obb
            corners_list = boxes.xyxyxyxy.cpu().numpy().astype(np.int32)
            confs = boxes.conf.cpu().numpy()
            clses = boxes.cls.cpu().numpy()
            count = len(corners_list)
            total_detected += count

            for i in range(count):
                pts = corners_list[i]
                conf = confs[i]
                cls_id = int(clses[i])
                cls_name = model.names.get(cls_id, str(cls_id))

                # 绘制绿色 OBB 旋转框
                cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

                # 中心点
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)

                label = f"{cls_name} {conf:.2f}"
                cv2.putText(vis, label, (pts[0][0], max(20, pts[0][1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # 状态 HUD
        hud_text = f"[{idx}/{len(img_files)}] {fname} | Detected: {count}"
        cv2.putText(vis, hud_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # 保存结果图
        out_path = os.path.join(args.output, f"pred_{fname}")
        cv2.imwrite(out_path, vis)
        print(f"[{idx}/{len(img_files)}] {fname} -> 识别到 {count} 根绝缘杆 -> 保存至 {out_path}")

        # 弹窗显示
        if not args.no_show:
            disp = cv2.resize(vis, (1024, int(1024 * frame.shape[0] / frame.shape[1])))
            cv2.imshow("YOLO-OBB Prediction Viewer", disp)
            key = cv2.waitKey(0) & 0xFF
            if key in [ord('q'), 27]:
                print("退出预览。")
                break

    if not args.no_show:
        cv2.destroyAllWindows()

    print("=" * 65)
    print(f"测试完成！共检测 {len(img_files)} 张图片，累计识别到 {total_detected} 根绝缘杆。")
    print(f"全部可视化检测图已存入: {args.output}")
    print("=" * 65)


if __name__ == '__main__':
    main()
