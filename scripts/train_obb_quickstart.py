#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLO-OBB 绝缘杆模型微调与验证快速启动脚本 (基于 Ultralytics YOLO11-OBB)
适用于 RTX 3090 Ti 训练环境，完成首批 100 张样本的流程打通与快速验证。
"""

import os
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description="YOLO-OBB 绝缘杆模型微调")
    parser.add_argument('--data', type=str, default='configs/data.yaml', help="数据集配置文件路径")
    parser.add_argument('--model', type=str, default='yolo11n-obb.pt', help="预训练基模 (yolo11n-obb.pt 或 yolov8n-obb.pt)")
    parser.add_argument('--epochs', type=int, default=100, help="训练轮数 (建议 100~150 轮让细长目标充分收敛)")
    parser.add_argument('--batch', type=int, default=4, help="批大小")
    parser.add_argument('--imgsz', type=int, default=1024, help="输入图像分辨率 (绝缘杆细长，建议 1024)")
    parser.add_argument('--device', type=str, default='0', help="GPU 编号 (0 代表 RTX 3090 Ti)")
    parser.add_argument('--project', type=str, default='runs/insulation_rod', help="保存结果目录")
    parser.add_argument('--name', type=str, default='yolo11n_obb_test', help="实验名称")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        print("[错误] 未安装 ultralytics 或 torch！")
        print("请在终端运行: pip install ultralytics torch torchvision")
        sys.exit(1)

    print("=" * 60)
    print("开始 YOLO-OBB 绝缘杆微调流程")
    print(f"CUDA 可用性: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"当前 GPU: {torch.cuda.get_device_name(0)}")
    print(f"基准模型: {args.model}")
    print(f"数据配置: {args.data}")
    print("=" * 60)

    # 1. 加载预训练 OBB 模型
    model = YOLO(args.model)

    # 2. 启动微调训练
    results = model.train(
        data=os.path.abspath(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        save_period=10,
        plots=True,
        exist_ok=True
    )

    print("=" * 60)
    print("训练完成！模型权重已保存至:")
    save_dir = getattr(results, 'save_dir', os.path.join(args.project, args.name))
    best_pt = os.path.join(save_dir, 'weights', 'best.pt')
    print(f"最佳模型: {best_pt}")
    print("=" * 60)

    # 3. 在验证集上执行精度评估
    print("正在评估验证集指标...")
    metrics = model.val(data=os.path.abspath(args.data), imgsz=args.imgsz)
    print(f"mAP50: {metrics.box.map50:.4f}" if hasattr(metrics, 'box') else f"OBB mAP50: {metrics.obb.map50:.4f}")


if __name__ == '__main__':
    main()
