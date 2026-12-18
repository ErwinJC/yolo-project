#!/usr/bin/env python3
"""把一个采集批次的 COCO Keypoints 标注转换为 YOLO Pose 暂存批次。"""
import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]


def convert(annotation, images_dir, output, batch, schema_path, source_batch, scene_group):
    output, images_dir = Path(output).resolve(), Path(images_dir).resolve()
    if output.exists():
        raise ValueError(f'输出已存在，拒绝覆盖: {output}')
    if not batch or Path(batch).name != batch or batch in ('.', '..'):
        raise ValueError('批次名必须是单个普通目录名')
    if not source_batch or Path(source_batch).name != source_batch or source_batch in ('.', '..'):
        raise ValueError('来源采集批次名必须是单个普通目录名')
    if not scene_group or Path(scene_group).name != scene_group or scene_group in ('.', '..'):
        raise ValueError('场景组名必须是单个普通目录名')
    schema = yaml.safe_load(Path(schema_path).read_text(encoding='utf-8'))
    names, keypoints = schema['classes'], schema['keypoints']
    if len(keypoints) != 7 or len(set(keypoints)) != 7 or len(names) != 2:
        raise ValueError('当前工具仅支持两个类别和七个互不重复的关键点')
    doc = json.loads(Path(annotation).read_text(encoding='utf-8'))
    cats = {}
    for cat in doc['categories']:
        if cat['name'] not in names or cat.get('keypoints') != keypoints:
            raise ValueError(f"类别名称或关键点顺序不匹配: {cat.get('name')}")
        if cat['id'] in cats or cat['name'] in cats.values():
            raise ValueError('类别 ID 或名称重复')
        cats[cat['id']] = cat['name']
    if set(cats.values()) != set(names):
        raise ValueError('COCO categories 必须包含两类且各自声明完整关键点顺序')
    images = {i['id']: i for i in doc['images']}
    if len(images) != len(doc['images']) or not images:
        raise ValueError('图片 ID 重复或没有图片')
    grouped = defaultdict(list)
    for ann in doc['annotations']:
        if ann['image_id'] not in images or ann['category_id'] not in cats or ann.get('iscrowd', 0):
            raise ValueError(f"标注引用无效或为 crowd: {ann.get('id')}")
        grouped[ann['image_id']].append(ann)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.convert-', dir=output.parent) as temp:
        tmp = Path(temp)
        for sub in ('images', 'labels', 'vis_check'):
            (tmp / sub).mkdir()
        records = []
        seen_names = set()
        for image_id, item in sorted(images.items(), key=lambda kv: str(kv[0])):
            rel = Path(item['file_name'])
            src = (images_dir / rel).resolve()
            if not src.is_relative_to(images_dir) or not src.is_file():
                raise ValueError(f'图片不存在或越出图片目录: {rel}')
            if src.suffix.lower() not in ('.jpg', '.jpeg', '.png') or src.stem in seen_names:
                raise ValueError(f'图片扩展名无效或文件名重复: {rel}')
            seen_names.add(src.stem)
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f'无法读取图片: {src}')
            h, w = img.shape[:2]
            if (w, h) != (item['width'], item['height']):
                raise ValueError(f'图片尺寸与 COCO 不符: {src}')
            labels = []
            for ann in grouped[image_id]:
                x, y, bw, bh = map(float, ann['bbox'])
                vals = ann['keypoints']
                if len(vals) != 21 or not all(math.isfinite(float(v)) for v in [x, y, bw, bh, *vals]):
                    raise ValueError(f"关键点数量或数值无效: {ann.get('id')}")
                if bw <= 0 or bh <= 0 or x < 0 or y < 0 or x+bw > w or y+bh > h:
                    raise ValueError(f"边界框越界: {ann.get('id')}")
                out = [names.index(cats[ann['category_id']]), (x+bw/2)/w, (y+bh/2)/h, bw/w, bh/h]
                for k in range(7):
                    px, py, vis = vals[3*k:3*k+3]
                    if vis not in (0, 1, 2) or (vis and not (0 <= px < w and 0 <= py < h)):
                        raise ValueError(f"关键点越界或可见性无效: {ann.get('id')} K{k}")
                    out.extend([px/w if vis else 0, py/h if vis else 0, int(vis)])
                    if vis:
                        pos = (round(px), round(py))
                        cv2.circle(img, pos, 4, (0, 255, 255) if vis == 2 else (0, 128, 255), -1)
                        cv2.putText(img, str(k), pos, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
                cv2.rectangle(img, (round(x), round(y)), (round(x+bw), round(y+bh)), (0,255,0), 2)
                cv2.putText(img, cats[ann['category_id']], (round(x), max(15, round(y)-4)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
                labels.append(' '.join(str(v) if isinstance(v, int) else f'{v:.8f}' for v in out))
            destname = src.name
            shutil.copy2(src, tmp / 'images' / destname)
            (tmp / 'labels' / (src.stem + '.txt')).write_text('\n'.join(labels) + ('\n' if labels else ''), encoding='utf-8')
            if not cv2.imwrite(str(tmp / 'vis_check' / (src.stem + '.jpg')), img):
                raise OSError(f'质检图保存失败: {src}')
            records.append({'file': destname, 'sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'label_sha256': hashlib.sha256((tmp / 'labels' / (src.stem + '.txt')).read_bytes()).hexdigest(), 'instances': len(labels)})
        (tmp / 'manifest.json').write_text(json.dumps({'batch': batch, 'source_batch': source_batch, 'scene_group': scene_group, 'schema_confirmed': bool(schema.get('confirmed')), 'keypoints': keypoints, 'classes': names, 'images': records}, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.rename(output)
    return len(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotation', required=True, help='COCO Keypoints JSON')
    p.add_argument('--images-dir', required=True)
    p.add_argument('--output', required=True, help='新的批次目录，不得存在')
    p.add_argument('--batch', required=True, help='本次标注包名称')
    p.add_argument('--source-batch', required=True, help='来源采集序列名称；同一序列的标注包必须相同')
    p.add_argument('--scene-group', required=True, help='相同场景及视角的采集包必须使用相同组名')
    p.add_argument('--schema', default=str(ROOT / 'configs/rack_pose/keypoints_schema.yaml'))
    a = p.parse_args()
    print(f'已转换 {convert(a.annotation, a.images_dir, a.output, a.batch, a.schema, a.source_batch, a.scene_group)} 张；请人工检查 vis_check。')


if __name__ == '__main__':
    main()
