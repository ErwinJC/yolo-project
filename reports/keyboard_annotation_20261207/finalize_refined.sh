#!/bin/bash
set -e
cd /home/jing/project/Yolo-project
while pgrep -f "refine_priors.py" > /dev/null; do sleep 10; done
echo "refine done $(date)"
python3 reports/keyboard_annotation_20261207/merge_shards.py
rm -rf reports/keyboard_annotation_20261207/labels_refined
python3 reports/keyboard_annotation_20261207/export_labels.py \
  --quads reports/keyboard_annotation_20261207/refined/quads_refined.json \
  --images dataset/keyboard_obb_1000/images/train \
  --out reports/keyboard_annotation_20261207/labels_refined
python3 reports/keyboard_annotation_20261207/check_labels.py \
  --images dataset/keyboard_obb_1000/images/train \
  --labels reports/keyboard_annotation_20261207/labels_refined \
  --out reports/keyboard_annotation_20261207/qa_refined --every 25
python3 reports/keyboard_annotation_20261207/zoom_montage.py \
  --images dataset/keyboard_obb_1000/images/train \
  --labels reports/keyboard_annotation_20261207/labels_refined \
  --out reports/keyboard_annotation_20261207/qa_refined \
  --frames 1,120,240,360,480,600,700,720,840,920,985,55,410,650,775,890 --tile 420 --cols 4
echo "finalize refined done $(date)"
