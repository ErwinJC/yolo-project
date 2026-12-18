import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


labelme = load('labelme_convert', 'scripts/rack_pose/convert_labelme_to_coco_pose.py')
coco_convert = load('coco_convert', 'scripts/rack_pose/convert_cvat_to_yolo_pose.py')


class LabelmeConversionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / 'images'
        self.ann = self.root / 'annotations'
        self.images.mkdir(); self.ann.mkdir()
        cv2.imwrite(str(self.images / 'frame.png'), np.zeros((80, 120, 3), dtype=np.uint8))
        self.schema = yaml.safe_load((ROOT / 'configs/rack_pose/keypoints_schema.yaml').read_text())
        # 测试数据独立于项目当前的人工确认状态。
        self.schema['confirmed'] = False
        self.schema_path = self.root / 'schema.yaml'
        self.schema_path.write_text(yaml.safe_dump(self.schema))
        self.rect = {'label': 'left_rack', 'shape_type': 'rectangle', 'group_id': 1, 'points': [[10, 15], [100, 70]], 'flags': {}}
        self.points = [{'label': k, 'shape_type': 'point', 'group_id': 1, 'points': [[20+i*5, 30]], 'flags': {'occluded': i == 1}} for i, k in enumerate(self.schema['keypoints'])]
        self.doc = {'imagePath': 'frame.png', 'imageWidth': 120, 'imageHeight': 80, 'flags': {}, 'shapes': [self.rect, *self.points]}

    def tearDown(self):
        self.tmp.cleanup()

    def write(self):
        (self.ann / 'frame.json').write_text(json.dumps(self.doc))

    def test_conversion_preserves_occluded_missing_and_existing_pipeline(self):
        last = self.schema['keypoints'][-1]
        self.doc['shapes'] = [self.rect, *self.points[:-1]]
        self.rect['flags']['missing_' + last] = True
        self.write()
        result = labelme.convert(self.images, self.ann, self.schema_path)
        points = result['annotations'][0]['keypoints']
        self.assertEqual(points[5], 1)
        self.assertEqual(points[-3:], [0, 0, 0])
        coco_file = self.root / 'coco.json'
        coco_file.write_text(json.dumps(result))
        out = self.root / 'converted'
        coco_convert.convert(coco_file, self.images, out, 'batch', self.schema_path, 'source', 'scene')
        values = (out / 'labels/frame.txt').read_text().split()
        self.assertEqual(len(values), 26)
        self.assertEqual(values[-3:], ['0', '0', '0'])
        self.assertFalse(json.loads((out / 'manifest.json').read_text())['schema_confirmed'])
        self.schema['confirmed'] = True
        self.schema_path.write_text(yaml.safe_dump(self.schema))
        confirmed = self.root / 'converted_confirmed'
        coco_convert.convert(coco_file, self.images, confirmed, 'batch', self.schema_path, 'source', 'scene')
        self.assertTrue(json.loads((confirmed / 'manifest.json').read_text())['schema_confirmed'])

    def test_incomplete_draft_is_not_silently_converted(self):
        self.doc['shapes'] = [self.rect, self.points[0]]
        self.write()
        with self.assertRaisesRegex(ValueError, '缺少关键点'):
            labelme.convert(self.images, self.ann, self.schema_path)
        self.doc['flags'] = {'draft': True}
        self.write()
        with self.assertRaisesRegex(ValueError, '草案禁止'):
            labelme.convert(self.images, self.ann, self.schema_path)

    def test_unannotated_and_unconfirmed_empty_are_rejected(self):
        with self.assertRaisesRegex(ValueError, '缺少人工标注'):
            labelme.convert(self.images, self.ann, self.schema_path)
        self.doc['shapes'] = []
        self.write()
        with self.assertRaisesRegex(ValueError, '负样本|negative'):
            labelme.convert(self.images, self.ann, self.schema_path)
        self.doc['flags'] = {'negative': True}
        self.write()
        self.assertEqual(labelme.convert(self.images, self.ann, self.schema_path)['annotations'], [])

    def test_unknown_group_or_out_of_box_are_rejected(self):
        self.points[0]['group_id'] = 9
        self.write()
        with self.assertRaisesRegex(ValueError, '找不到所属支架框'):
            labelme.convert(self.images, self.ann, self.schema_path)
        self.points[0]['group_id'] = 1
        self.points[0]['points'] = [[110, 75]]
        self.write()
        with self.assertRaisesRegex(ValueError, '所属框外'):
            labelme.convert(self.images, self.ann, self.schema_path)


if __name__ == '__main__':
    unittest.main()
