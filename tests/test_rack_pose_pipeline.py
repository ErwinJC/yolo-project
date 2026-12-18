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
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = load('convert', 'scripts/rack_pose/convert_cvat_to_yolo_pose.py')
splitter = load('splitter', 'scripts/rack_pose/split_batches.py')


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.schema = yaml.safe_load((ROOT / 'configs/rack_pose/keypoints_schema.yaml').read_text())
        self.schema['confirmed'] = True
        self.schema_file = self.root / 'schema.yaml'
        self.schema_file.write_text(yaml.safe_dump(self.schema))

    def tearDown(self):
        self.temp.cleanup()

    def make_batch(self, batch, value, negative=False, source=None, scene=None):
        folder = self.root / ('source_' + batch)
        folder.mkdir()
        image = np.full((60, 80, 3), value, dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(folder / 'frame.png'), image))
        cats = [{'id': 10+i, 'name': name, 'keypoints': self.schema['keypoints']} for i, name in enumerate(self.schema['classes'])]
        points = [v for k in range(7) for v in (10+k, 20+k, 0 if k == 6 else 2)]
        doc = {'images': [{'id': 1, 'file_name': 'frame.png', 'width': 80, 'height': 60}], 'categories': cats,
               'annotations': [] if negative else [{'id': 1, 'image_id': 1, 'category_id': 10, 'bbox': [4, 5, 40, 30], 'keypoints': points, 'iscrowd': 0}]}
        annotation = folder / 'ann.json'
        annotation.write_text(json.dumps(doc))
        dest = self.root / batch
        convert.convert(annotation, folder, dest, batch, self.schema_file, source or batch, scene or source or batch)
        return dest

    def test_conversion_and_grouped_split(self):
        batches = [self.make_batch('b1', 10), self.make_batch('b2', 20, True), self.make_batch('b3', 30)]
        label = (batches[0] / 'labels/frame.txt').read_text().split()
        self.assertEqual(len(label), 26)
        self.assertEqual(label[-3:], ['0', '0', '0'])
        self.assertEqual((batches[1] / 'labels/frame.txt').read_text(), '')
        result = splitter.split(batches, self.root / 'processed')
        self.assertEqual(result, {'train': 1, 'val': 1, 'test': 1})
        audit = json.loads((self.root / 'processed/split_manifest.json').read_text())
        self.assertEqual(len(set(audit['batch_assignments'].values())), 3)
        self.assertTrue(audit['schema_confirmed_for_all_batches'])
        with self.assertRaises(ValueError):
            splitter.split(batches, self.root / 'processed')

    def test_duplicate_and_modified_labels_are_rejected(self):
        batches = [self.make_batch('b1', 10), self.make_batch('b2', 20), self.make_batch('b3', 10)]
        with self.assertRaisesRegex(ValueError, '重复图片'):
            splitter.split(batches, self.root / 'processed')
        self.assertFalse((self.root / 'processed').exists())
        batches[2] = self.make_batch('b4', 40)
        (batches[0] / 'labels/frame.txt').write_text('modified')
        with self.assertRaisesRegex(ValueError, '清单不符'):
            splitter.split(batches, self.root / 'processed')

    def test_annotation_packages_from_same_source_remain_together(self):
        batches = [self.make_batch('b1', 10, source='capture1'),
                   self.make_batch('b2', 20, source='capture1'),
                   self.make_batch('b3', 30, source='capture2'),
                   self.make_batch('b4', 40, source='capture3')]
        splitter.split(batches, self.root / 'processed')
        audit = json.loads((self.root / 'processed/split_manifest.json').read_text())
        self.assertEqual(audit['batch_assignments']['b1'], audit['batch_assignments']['b2'])
        self.assertEqual(len(audit['source_assignments']), 3)

    def test_distinct_sources_with_same_scene_stay_together(self):
        batches = [self.make_batch('rod', 11, source='capture1', scene='same_view'),
                   self.make_batch('empty', 22, source='capture2', scene='same_view'),
                   self.make_batch('far', 33, scene='other_view'),
                   self.make_batch('third', 44, scene='third_view')]
        splitter.split(batches, self.root / 'processed')
        audit = json.loads((self.root / 'processed/split_manifest.json').read_text())
        self.assertEqual(audit['batch_assignments']['rod'], audit['batch_assignments']['empty'])
        self.assertEqual(len(audit['scene_assignments']), 3)

    def test_one_source_cannot_claim_different_scenes(self):
        batches = [self.make_batch('b1', 10, source='same_source', scene='a'),
                   self.make_batch('b2', 20, source='same_source', scene='b'),
                   self.make_batch('b3', 30, scene='c')]
        with self.assertRaisesRegex(ValueError, '同一来源采集批次'):
            splitter.split(batches, self.root / 'processed')

    def test_mismatched_keypoint_order_does_not_publish_output(self):
        batch = self.make_batch('b1', 10)
        docpath = self.root / 'source_b1/ann.json'
        doc = json.loads(docpath.read_text())
        doc['categories'][0]['keypoints'].reverse()
        docpath.write_text(json.dumps(doc))
        target = self.root / 'invalid'
        with self.assertRaisesRegex(ValueError, '顺序不匹配'):
            convert.convert(docpath, self.root / 'source_b1', target, 'invalid', self.schema_file, 'source_b1', 'scene_b1')
        self.assertFalse(target.exists())
        self.assertTrue(batch.exists())


if __name__ == '__main__':
    unittest.main()
