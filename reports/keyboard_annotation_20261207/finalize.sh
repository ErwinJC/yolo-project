#!/bin/bash
set -e
cd /home/jing/project/Yolo-project
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 10; done
echo "tracking finished at $(date)"
python3 reports/keyboard_annotation_20261207/export_labels.py \
  --quads reports/keyboard_annotation_20261207/tracking/quads.json \
  --images dataset/keyboard_obb_1000/images/train \
  --out dataset/keyboard_obb_1000/labels/train \
  --pilot-images dataset/keyboard_obb_1000/pilot/images/train \
  --pilot-labels dataset/keyboard_obb_1000/pilot/labels/train
python3 reports/keyboard_annotation_20261207/check_labels.py \
  --images dataset/keyboard_obb_1000/images/train \
  --labels dataset/keyboard_obb_1000/labels/train \
  --out reports/keyboard_annotation_20261207/qa --every 25
python3 reports/keyboard_annotation_20261207/qa_confidence.py \
  --checkpoint reports/keyboard_annotation_20261207/tracking/checkpoint.json \
  --images dataset/keyboard_obb_1000/images/train \
  --out reports/keyboard_annotation_20261207/qa
echo "finalize done at $(date)"
