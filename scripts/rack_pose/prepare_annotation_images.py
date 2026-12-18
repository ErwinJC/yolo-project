#!/usr/bin/env python3
"""从一个采集批次按时间均匀抽图，供人工标注；保留原图方向和溯源信息。"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


def prepare(batch, output, count):
    batch, output = Path(batch).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f'输出已存在，拒绝覆盖: {output}')
    images = sorted((batch / 'images').glob('frame_*.png'))
    if count < 1 or count > len(images):
        raise ValueError(f'抽样数量应在 1 到 {len(images)} 之间')
    indices = [round(i * (len(images) - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.annotation-', dir=output.parent) as temp:
        tmp = Path(temp)
        (tmp / 'images').mkdir()
        samples = []
        for i in indices:
            image = images[i]
            meta = batch / 'meta' / (image.stem + '.json')
            if not meta.is_file():
                raise ValueError(f'缺少元数据: {meta}')
            shutil.copy2(image, tmp / 'images' / image.name)
            samples.append({'image': image.name, 'source_meta': str(meta), 'sha256': hashlib.sha256(image.read_bytes()).hexdigest()})
        manifest = {'source_batch': str(batch), 'sampling': '同一批次按时间均匀抽样；不是独立场景', 'image_orientation': '未旋转，保持相机原始像素坐标', 'count': count, 'samples': samples}
        (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.rename(output)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--count', type=int, default=12)
    a = p.parse_args()
    print(f'已准备 {prepare(a.batch, a.output, a.count)} 张待标注图像。')


if __name__ == '__main__':
    main()
