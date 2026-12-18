#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数据集划分工具 (Train / Val Split)
将标注好的图片与 YOLO-OBB 标签按照比例划分为 train 与 val，生成标准 Ultralytics 目录结构。
"""

import os
import shutil
import random
import argparse


def split_dataset(raw_img_dir, raw_lbl_dir, output_root, val_ratio=0.2, seed=42):
    random.seed(seed)

    # 支持的图像格式
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
    all_imgs = sorted([f for f in os.listdir(raw_img_dir) if f.lower().endswith(valid_exts)])

    if not all_imgs:
        print(f"[错误] 目录中未找到图像: {raw_img_dir}")
        return

    # 检查配对标签
    paired_samples = []
    unlabeled_count = 0
    for img_name in all_imgs:
        base_name = os.path.splitext(img_name)[0]
        lbl_name = f"{base_name}.txt"
        lbl_path = os.path.join(raw_lbl_dir, lbl_name)
        if os.path.exists(lbl_path):
            paired_samples.append((img_name, lbl_name))
        else:
            unlabeled_count += 1

    print(f"检测到原始图像总数: {len(all_imgs)}")
    print(f"已标注样本数: {len(paired_samples)} | 未标注样本数: {unlabeled_count}")

    if not paired_samples:
        print(f"[提示] 请先将标注导出的 .txt 标签放置在: {raw_lbl_dir}")
        return

    # 打乱并划分
    random.shuffle(paired_samples)
    val_count = int(len(paired_samples) * val_ratio)
    train_count = len(paired_samples) - val_count

    splits = {
        'train': paired_samples[:train_count],
        'val': paired_samples[train_count:]
    }

    # 创建目标目录
    for split_name in ['train', 'val']:
        os.makedirs(os.path.join(output_root, 'images', split_name), exist_ok=True)
        os.makedirs(os.path.join(output_root, 'labels', split_name), exist_ok=True)

    # 复制文件
    for split_name, samples in splits.items():
        print(f"正在构建 {split_name} 集 ({len(samples)} 个样本)...")
        for img_name, lbl_name in samples:
            src_img = os.path.join(raw_img_dir, img_name)
            src_lbl = os.path.join(raw_lbl_dir, lbl_name)

            dst_img = os.path.join(output_root, 'images', split_name, img_name)
            dst_lbl = os.path.join(output_root, 'labels', split_name, lbl_name)

            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_lbl, dst_lbl)

    print("=" * 60)
    print("划分完成！")
    print(f"训练集: {len(splits['train'])} 张 -> {output_root}/images/train")
    print(f"验证集: {len(splits['val'])} 张 -> {output_root}/images/val")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="划分 YOLO 数据集为 train/val")
    parser.add_argument('--images', type=str, default='dataset/raw_100/images', help="原始图片目录")
    parser.add_argument('--labels', type=str, default='dataset/raw_100/labels', help="原始标签目录")
    parser.add_argument('--output', type=str, default='dataset/yolo_obb', help="输出根目录")
    parser.add_argument('--val_ratio', type=float, default=0.2, help="验证集比例 (默认 0.2 即 8:2)")
    parser.add_argument('--seed', type=int, default=42, help="随机种子")
    args = parser.parse_args()

    split_dataset(args.images, args.labels, args.output, args.val_ratio, args.seed)
