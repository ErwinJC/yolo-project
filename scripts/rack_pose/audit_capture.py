#!/usr/bin/env python3
"""只读检查一个 RGB-D 采集批次；不判断配准或场景是否满足训练要求。"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


def audit(batch):
    batch = Path(batch).resolve()
    paths = sorted((batch / 'meta').glob('frame_*.json'))
    if not paths:
        raise ValueError('批次没有元数据')
    results, image_hashes, previous, adjacent = [], set(), None, []
    for path in paths:
        errors, record = [], {'frame': path.stem}
        try:
            meta = json.loads(path.read_text(encoding='utf-8'))
            rgb = cv2.imread(str(batch / 'images' / (path.stem + '.png')), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(batch / 'depth' / (path.stem + '.png')), cv2.IMREAD_UNCHANGED)
            if rgb is None or depth is None:
                raise ValueError('图片缺失或无法读取')
            for name, arr in (('camera_info', rgb), ('depth_camera_info', depth)):
                info = meta[name]
                if (info['height'], info['width']) != arr.shape[:2] or len(info['k']) != 9 or info['k'][0] <= 0 or info['k'][4] <= 0:
                    errors.append(name + '尺寸或内参无效')
            if depth.dtype != np.uint16 or len(depth.shape) != 2 or meta['depth_encoding'] not in ('16UC1', 'mono16'):
                errors.append('深度编码或类型无效')
            if meta['camera_info']['frame_id'] != meta['rgb_frame_id'] or meta['depth_camera_info']['frame_id'] != meta['depth_frame_id']:
                errors.append('相机参数与图像坐标系不一致')
            for key, frame in (('tf', meta['rgb_frame_id']), ('depth_tf', meta['depth_frame_id'])):
                tf = meta[key]
                numbers = tf['translation_m'] + tf['rotation_xyzw']
                if tf['source_frame'] != frame or not tf['target_frame'] or len(numbers) != 7 or not all(math.isfinite(float(x)) for x in numbers):
                    errors.append(key + '无效')
            actual_diff = abs(int(meta['rgb_stamp_ns']) - int(meta['depth_stamp_ns'])) / 1e6
            if not (meta['rgb_stamp_ns'] > 0 and meta['depth_stamp_ns'] > 0 and actual_diff <= 50 and abs(actual_diff - meta['sync_diff_ms']) < 0.001):
                errors.append('图像时间戳无效或同步差超过50毫秒')
            for age_key in ('rgb_source_age_ms', 'depth_source_age_ms'):
                if age_key in meta and math.isfinite(float(meta[age_key])):
                    record[age_key] = round(float(meta[age_key]), 3)
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            record.update(sync_diff_ms=round(actual_diff, 3), depth_nonzero_fraction=round(float(np.count_nonzero(depth) / depth.size), 4), image_sha256=digest)
            if digest in image_hashes:
                errors.append('图像像素与本批次其他图完全相同')
            image_hashes.add(digest)
            if previous is not None and rgb.shape == previous.shape:
                adjacent.append(float(np.abs(rgb.astype(np.int16) - previous.astype(np.int16)).mean()))
            previous = rgb
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            errors.append(str(exc))
        record['errors'] = errors
        results.append(record)
    expected = {x['frame'] for x in results}
    extra_images = sorted(p.stem for p in (batch / 'images').glob('frame_*.png') if p.stem not in expected)
    extra_depth = sorted(p.stem for p in (batch / 'depth').glob('frame_*.png') if p.stem not in expected)
    valid = sum(not item['errors'] for item in results)
    return {'batch': str(batch), 'frames': len(results), 'valid_frames': valid, 'extra_images_without_metadata': extra_images, 'extra_depth_without_metadata': extra_depth,
            'adjacent_mean_absolute_pixel_difference_range': [round(min(adjacent), 3), round(max(adjacent), 3)] if adjacent else None,
            'limitations': '像素差异不等于视角独立；同步时间差不证明配准、深度单位或绝对时间正确。', 'details': results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch')
    p.add_argument('--output', help='可选的新 JSON 报告文件，不覆盖')
    args = p.parse_args()
    result = audit(args.batch)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with Path(args.output).open('x', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)
    if result['valid_frames'] != result['frames'] or result['extra_images_without_metadata'] or result['extra_depth_without_metadata']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
