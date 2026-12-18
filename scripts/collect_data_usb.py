#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
本地 USB/Webcam 简易图像采集工具
用于在机器人未开机或离线调试时，快速测试数据采集、快捷键抓拍与目录保存流程。
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2


def main():
    parser = argparse.ArgumentParser(description="本地 USB 摄像头快速测试采集工具")
    parser.add_argument('--device', type=int, default=0, help="摄像头设备编号 (默认 /dev/video0)")
    parser.add_argument('--output_dir', type=str, default='dataset/raw_100/images', help="保存图片的目标目录")
    parser.add_argument('--target_count', type=int, default=100, help="计划采集数量")
    parser.add_argument('--width', type=int, default=1280, help="采集宽度")
    parser.add_argument('--height', type=int, default=720, help="采集高度")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头设备: /dev/video{args.device}")
        return

    # 获取起始编号
    existing = [f for f in os.listdir(args.output_dir) if f.startswith('frame_') and f.endswith('.jpg')]
    count = 0
    if existing:
        indices = [int(f.split('_')[1].split('.')[0]) for f in existing if f.split('_')[1].split('.')[0].isdigit()]
        count = max(indices) if indices else 0

    print("=" * 60)
    print(f"USB 摄像头采集工具已启动 | 设备: /dev/video{args.device}")
    print(f"目标保存目录: {args.output_dir}")
    print(f"当前已存: {count} 张 | 目标数量: {args.target_count} 张")
    print("操作提示: 在预览窗口中按 [空格键] 抓拍，按 [Q] 退出")
    print("=" * 60)

    flash = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[警告] 无法读取视频帧")
            break

        disp = frame.copy()
        status_text = f"Collected: {count}/{args.target_count}"
        color = (0, 255, 0) if count >= args.target_count else (0, 255, 255)
        cv2.putText(disp, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(disp, "[SPACE]: Capture  |  [Q]: Quit", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if flash > 0:
            cv2.rectangle(disp, (0, 0), (disp.shape[1], disp.shape[0]), (0, 255, 0), 8)
            flash -= 1

        cv2.imshow("USB Camera Collector", disp)
        key = cv2.waitKey(20) & 0xFF

        if key == 32:  # 空格键
            count += 1
            filename = f"frame_{count:04d}.jpg"
            filepath = os.path.join(args.output_dir, filename)
            cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            flash = 6
            print(f"[成功抓拍 {count}/{args.target_count}] -> {filepath}")
            if count >= args.target_count:
                print(f"已达到预定目标 {args.target_count} 张！")
        elif key == ord('q') or key == 27:
            print("退出采集")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
