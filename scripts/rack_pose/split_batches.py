#!/usr/bin/env python3
"""按场景和采集批次整体划分数据，拒绝重复图片跨批次泄漏。"""
import argparse
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path

import yaml


def split(batch_dirs, output, seed=42):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f'输出已存在，拒绝覆盖: {output}')
    batches, hashes, schemas = [], {}, []
    for path in map(lambda p: Path(p).resolve(), batch_dirs):
        manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
        name = manifest['batch']
        if not name or Path(name).name != name or name in ('.', '..') or any(b['name'] == name for b in batches):
            raise ValueError(f'批次名无效或重复: {name}')
        if not manifest['images']:
            raise ValueError(f'空批次: {name}')
        schemas.append((manifest['classes'], manifest['keypoints']))
        for rec in manifest['images']:
            file = rec['file']
            if Path(file).name != file:
                raise ValueError('清单图片路径无效')
            image = path / 'images' / file
            label = path / 'labels' / (Path(file).stem + '.txt')
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest != rec['sha256'] or not label.is_file() or hashlib.sha256(label.read_bytes()).hexdigest() != rec['label_sha256']:
                raise ValueError(f'图片或标签与批次清单不符: {image}')
            if digest in hashes:
                raise ValueError(f'发现完全重复图片: {hashes[digest]} 和 {image}')
            hashes[digest] = str(image)
        source = manifest.get('source_batch')
        if not source or Path(source).name != source or source in ('.', '..'):
            raise ValueError(f'来源采集批次无效: {name}')
        scene = manifest.get('scene_group')
        if not scene or Path(scene).name != scene or scene in ('.', '..'):
            raise ValueError(f'场景组无效: {name}')
        batches.append({'name': name, 'source': source, 'scene': scene, 'path': path, 'images': manifest['images'], 'schema_confirmed': manifest['schema_confirmed']})
    if any(s != schemas[0] for s in schemas):
        raise ValueError('类别和关键点定义必须一致')
    groups, source_scenes = {}, {}
    for batch in batches:
        previous_scene = source_scenes.setdefault(batch['source'], batch['scene'])
        if previous_scene != batch['scene']:
            raise ValueError('同一来源采集批次不能属于多个场景组: ' + batch['source'])
        groups.setdefault(batch['scene'], []).append(batch)
    if len(groups) < 3:
        raise ValueError('至少需要三个场景组；场景组名称不证明实际独立')
    rng = random.Random(seed)
    grouped = list(groups.items())
    rng.shuffle(grouped)
    grouped.sort(key=lambda item: sum(len(b['images']) for b in item[1]), reverse=True)
    subsets = ('train', 'val', 'test')
    target = {'train': .7, 'val': .2, 'test': .1}
    total = sum(len(b['images']) for b in batches)
    counts = dict.fromkeys(subsets, 0)
    assignments, source_assignments, scene_assignments = {}, {}, {}
    # 每个集合先分得一个来源批次；其余来源选择总偏差最小的集合。
    for idx, (scene, members) in enumerate(grouped):
        size = sum(len(b['images']) for b in members)
        if idx < 3:
            subset = subsets[idx]
        else:
            subset = min(subsets, key=lambda s: sum(((counts[k] + (size if k == s else 0))/total-target[k])**2 for k in subsets))
        counts[subset] += size
        scene_assignments[scene] = subset
        for batch in members:
            source_assignments[batch['source']] = subset
            assignments[batch['name']] = subset
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.split-', dir=output.parent) as temp:
        tmp = Path(temp)
        for kind in ('images', 'labels'):
            for subset in subsets:
                (tmp / kind / subset).mkdir(parents=True)
        output_names = set()
        inventory = []
        for batch in batches:
            sub = assignments[batch['name']]
            for rec in batch['images']:
                src = batch['path'] / 'images' / rec['file']
                basename = batch['name'] + '__' + src.name
                label_name = Path(basename).stem + '.txt'
                if label_name in output_names:
                    raise ValueError(f'切分输出文件名冲突: {label_name}')
                output_names.add(label_name)
                shutil.copy2(src, tmp / 'images' / sub / basename)
                shutil.copy2(batch['path'] / 'labels' / (src.stem + '.txt'), tmp / 'labels' / sub / (Path(basename).stem + '.txt'))
                inventory.append({'split': sub, 'batch': batch['name'], 'source': batch['source'], 'scene': batch['scene'], 'image': basename, 'sha256': rec['sha256'], 'label_sha256': rec['label_sha256']})
        config = {'path': str(output), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'names': dict(enumerate(schemas[0][0])), 'kpt_shape': [7, 3], 'flip_idx': list(range(7))}
        (tmp / 'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
        audit = {'seed': seed, 'counts': counts, 'batch_assignments': assignments, 'source_assignments': source_assignments, 'scene_assignments': scene_assignments, 'target_ratios': target, 'schema_confirmed_for_all_batches': all(b['schema_confirmed'] for b in batches), 'classes': schemas[0][0], 'keypoints': schemas[0][1], 'duplicate_sha256': False, 'inventory': inventory}
        (tmp / 'split_manifest.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.rename(output)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batches', nargs='+', required=True)
    p.add_argument('--output', required=True, help='新的 processed 目录，不得存在')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    print('切分完成，图片数:', split(a.batches, a.output, a.seed))
    print('实际比例取决于批次大小，请检查 split_manifest.json。')


if __name__ == '__main__':
    main()
