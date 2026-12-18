#!/usr/bin/env python3
import json
from pathlib import Path

import sys

out = Path('/home/jing/project/Yolo-project/reports/keyboard_annotation_20261207/refined')
data = {}
stats = []
for p in sorted(out.glob('shard_*.json')):
    data.update(json.load(open(p)))
for p in sorted(out.glob('stats_*.json')):
    stats.extend(json.load(open(p)))

quads = {k: v for k, v in sorted(data.items(), key=lambda kv: int(kv[0]))}
json.dump(quads, open(out / 'quads_refined.json', 'w'))
json.dump(stats, open(out / 'stats_refined.json', 'w'))
print('merged', len(quads), 'frames', len(stats), 'stats')
