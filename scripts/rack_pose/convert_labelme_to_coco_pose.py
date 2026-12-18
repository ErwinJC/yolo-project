#!/usr/bin/env python3
"""将逐图的 LabelMe 矩形和关键点标注转换为 COCO Keypoints。"""
import argparse
import json
import math
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]


def point(shape, expected_count, context):
    points = shape.get('points')
    if not isinstance(points, list) or len(points) != expected_count:
        raise ValueError(f'{context} 点数不正确')
    parsed = []
    for item in points:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f'{context} 坐标格式不正确')
        xy = [float(v) for v in item]
        if not all(math.isfinite(v) for v in xy):
            raise ValueError(f'{context} 坐标必须是有限数值')
        parsed.append(xy)
    return parsed


def convert(images_dir, annotations_dir, schema_path):
    images_dir, annotations_dir = Path(images_dir), Path(annotations_dir)
    schema = yaml.safe_load(Path(schema_path).read_text(encoding='utf-8'))
    names, keypoints = schema['classes'], schema['keypoints']
    if len(names) != 2 or len(set(names)) != 2 or len(keypoints) != 7 or len(set(keypoints)) != 7:
        raise ValueError('需要两类支架及七个名称不重复的关键点')
    categories = [{'id': i+1, 'name': name, 'keypoints': keypoints, 'skeleton': []} for i, name in enumerate(names)]
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not images or len({p.stem for p in images}) != len(images):
        raise ValueError('图片为空或存在同名图片')
    coco = {'images': [], 'annotations': [], 'categories': categories}
    for image_id, image in enumerate(images, start=1):
        path = annotations_dir / (image.stem + '.json')
        if not path.is_file():
            raise ValueError(f'缺少人工标注 JSON，禁止把未标注图片当作负样本: {path}')
        doc = json.loads(path.read_text(encoding='utf-8'))
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f'无法读取图片: {image}')
        height, width = img.shape[:2]
        if (doc.get('imageWidth'), doc.get('imageHeight')) != (width, height) or Path(doc.get('imagePath', '')).name != image.name:
            raise ValueError(f'图片路径或尺寸与标注不一致: {path}')
        shapes = doc.get('shapes')
        if not isinstance(shapes, list):
            raise ValueError(f'标注形状格式错误: {path}')
        if doc.get('flags', {}).get('draft') is True:
            raise ValueError(f'草案禁止转为正式标签，请先人工核对并取消 draft 标志: {path}')
        negative = doc.get('flags', {}).get('negative') is True
        if (not shapes and not negative) or (shapes and negative):
            raise ValueError(f'空标注必须显式声明 negative=true，正样本不能声明 negative=true: {path}')
        groups = {}
        for shape in shapes:
            group = shape.get('group_id')
            if isinstance(group, bool) or not isinstance(group, int) or group < 0:
                raise ValueError(f'每个矩形和点都必须填写非负整数 group_id: {path}')
            slot = groups.setdefault(group, {'rect': None, 'points': {}})
            label, kind = shape.get('label'), shape.get('shape_type')
            if kind == 'rectangle' and label in names:
                if slot['rect'] is not None:
                    raise ValueError(f'同一 group_id 有多个支架矩形: {path} group={group}')
                slot['rect'] = shape
            elif kind == 'point' and label in keypoints:
                if label in slot['points']:
                    raise ValueError(f'同一实例的关键点重复: {path} {label}')
                slot['points'][label] = shape
            else:
                raise ValueError(f'未知标注类型或名称: {path} {kind} {label}')
        for group, item in groups.items():
            if item['rect'] is None:
                raise ValueError(f'关键点找不到所属支架框: {path} group={group}')
        coco['images'].append({'id': image_id, 'file_name': image.name, 'width': width, 'height': height})
        for group, item in sorted(groups.items()):
            rect = item['rect']
            if rect is None:
                raise ValueError(f'关键点找不到所属支架框: {path} group={group}')
            (x1, y1), (x2, y2) = point(rect, 2, str(path))
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f'边界框越界或面积为零: {path} group={group}')
            flags = rect.get('flags') or {}
            coords = []
            visible_count = 0
            for name in keypoints:
                shape = item['points'].get(name)
                missing = flags.get('missing_' + name) is True
                if shape is None:
                    if not missing:
                        raise ValueError(f'缺少关键点或未声明不可见: {path} group={group} {name}')
                    coords.extend([0, 0, 0])
                    continue
                if missing:
                    raise ValueError(f'关键点同时被标记为不可见和已标注: {path} {name}')
                (x, y), = point(shape, 1, str(path))
                if not (0 <= x < width and 0 <= y < height and x1 <= x <= x2 and y1 <= y <= y2):
                    raise ValueError(f'关键点在图片或所属框外: {path} {name}')
                shape_flags = shape.get('flags') or {}
                if shape_flags.get('occluded', False) not in (True, False):
                    raise ValueError(f'occluded 标志应为布尔值: {path} {name}')
                visibility = 1 if shape_flags.get('occluded') is True else 2
                coords.extend([x, y, visibility])
                visible_count += 1
            coco['annotations'].append({'id': len(coco['annotations'])+1, 'image_id': image_id,
                                        'category_id': names.index(rect['label'])+1,
                                        'bbox': [x1, y1, x2-x1, y2-y1], 'area': (x2-x1)*(y2-y1),
                                        'iscrowd': 0, 'keypoints': coords, 'num_keypoints': visible_count})
    return coco


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images-dir', required=True, help='逐帧原图目录')
    p.add_argument('--annotations-dir', required=True, help='逐图对应的 LabelMe JSON 目录')
    p.add_argument('--schema', default=str(ROOT / 'configs/rack_pose/keypoints_schema.yaml'))
    p.add_argument('--output', required=True, help='新的 COCO JSON，不得存在')
    a = p.parse_args()
    result = convert(a.images_dir, a.annotations_dir, a.schema)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"已转换 {len(result['images'])} 张图片、{len(result['annotations'])} 个支架实例：{output}")


if __name__ == '__main__':
    main()
