#!/usr/bin/env python3
"""根据候选关键点定义生成 LabelMe 标签及可见性标志文件。"""
import argparse
import json
import re
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def prepare(schema_file, output):
    schema = yaml.safe_load(Path(schema_file).read_text(encoding='utf-8'))
    classes, points = schema['classes'], schema['keypoints']
    if len(classes) != 2 or len(points) != 7 or len(set(classes+points)) != 9:
        raise ValueError('需要两类支架和七个名称互异的关键点')
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f'输出目录已存在，拒绝覆盖: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    class_regex = '^(' + '|'.join(re.escape(v) for v in classes) + ')$'
    point_regex = '^(' + '|'.join(re.escape(v) for v in points) + ')$'
    flags = {class_regex: ['missing_' + key for key in points], point_regex: ['occluded']}
    with tempfile.TemporaryDirectory(prefix='.labelme-', dir=output.parent) as temp:
        tmp = Path(temp)
        (tmp / 'labels.txt').write_text('\n'.join(classes+points) + '\n', encoding='utf-8')
        (tmp / 'label_flags.json').write_text(json.dumps(flags, ensure_ascii=False, indent=2), encoding='utf-8')
        (tmp / 'schema_snapshot.json').write_text(json.dumps({'confirmed': bool(schema.get('confirmed')), 'classes': classes, 'keypoints': points}, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.rename(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema', default=str(ROOT / 'configs/rack_pose/keypoints_schema.yaml'))
    p.add_argument('--output', required=True)
    a = p.parse_args()
    prepare(a.schema, a.output)
    print('已生成 LabelMe 标签及可见性配置；候选定义是否确认请查看 schema_snapshot.json。')


if __name__ == '__main__':
    main()
