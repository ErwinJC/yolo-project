#!/usr/bin/env python3
"""训练支架 Pose；仅接受物理确认且已按批次划分的数据。"""
import argparse
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, help='切分工具生成的 data.yaml')
    p.add_argument('--weights', default=str(ROOT / 'models/pretrained/yolo11m-pose.pt'))
    p.add_argument('--name', default='yolo11m_pose_v1')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='0')
    a = p.parse_args()
    data, weights = Path(a.data).resolve(), Path(a.weights).resolve()
    schema = yaml.safe_load((ROOT / 'configs/rack_pose/keypoints_schema.yaml').read_text(encoding='utf-8'))
    audit = json.loads((data.parent / 'split_manifest.json').read_text(encoding='utf-8'))
    if not schema.get('confirmed') or not audit.get('schema_confirmed_for_all_batches'):
        raise SystemExit('拒绝训练：实物关键点定义或批次标注尚未确认。')
    if audit.get('keypoints') != schema['keypoints'] or audit.get('classes') != schema['classes']:
        raise SystemExit('拒绝训练：当前关键点定义与数据集不一致。')
    config = yaml.safe_load(data.read_text(encoding='utf-8'))
    if (Path(config['path']).resolve() != data.parent or config['kpt_shape'] != [7, 3]
            or config.get('names') != dict(enumerate(schema['classes']))
            or any(config.get(part) != f'images/{part}' for part in ('train', 'val', 'test'))):
        raise SystemExit('拒绝训练：数据集路径或关键点形状不匹配。')
    inventory = audit.get('inventory', [])
    if not inventory or any(not audit['counts'].get(part) for part in ('train', 'val', 'test')):
        raise SystemExit('拒绝训练：数据清单为空或缺少训练、验证、测试集。')
    seen = set()
    expected_images, expected_labels = set(), set()
    for item in inventory:
        part, image = item['split'], item['image']
        if part not in ('train', 'val', 'test') or Path(image).name != image:
            raise SystemExit('拒绝训练：数据清单包含无效路径。')
        image_path = data.parent / 'images' / part / image
        label_path = data.parent / 'labels' / part / (Path(image).stem + '.txt')
        try:
            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            label_hash = hashlib.sha256(label_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise SystemExit(f'拒绝训练：数据缺失：{exc}')
        if image_hash != item['sha256'] or label_hash != item['label_sha256'] or image_hash in seen:
            raise SystemExit('拒绝训练：图片或标签被修改，或存在重复图片。')
        seen.add(image_hash)
        expected_images.add(image_path)
        expected_labels.add(label_path)
    actual_images = {p for part in ('train', 'val', 'test') for p in (data.parent / 'images' / part).iterdir() if p.is_file()}
    actual_labels = {p for part in ('train', 'val', 'test') for p in (data.parent / 'labels' / part).glob('*.txt')}
    if actual_images != expected_images or actual_labels != expected_labels:
        raise SystemExit('拒绝训练：数据目录与清单不一致。')
    if not weights.is_file():
        raise SystemExit(f'缺少本地预训练权重: {weights}')
    if not a.name or Path(a.name).name != a.name or (ROOT / 'runs/rack_pose' / a.name).exists():
        raise SystemExit('实验名称无效或已存在，拒绝覆盖。')
    import torch
    if a.device != 'cpu' and not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用；请检查 GPU 或显式指定 --device cpu。')
    from ultralytics import YOLO
    YOLO(str(weights)).train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=8, patience=30, fliplr=0.0, mosaic=0.2, close_mosaic=20, degrees=10.0, scale=0.3, save_period=10, project=str(ROOT / 'runs/rack_pose'), name=a.name, exist_ok=False)


if __name__ == '__main__':
    main()
