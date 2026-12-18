#!/usr/bin/env python3
"""只验证训练迭代；禁止评价与部署，所有输出留在本目录。"""
from pathlib import Path
import json
import os

os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/rack-smoke-ultralytics')

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


class TrainingOnlyPoseTrainer(PoseTrainer):
    def validate(self):
        print('SMOKE: 不运行验证，单场景不得用于性能评估。', flush=True)
        return {}, 0.0

    def final_eval(self):
        print('SMOKE: 不执行最终验证或导出。', flush=True)


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用，冒烟检查未运行')
    target = HERE / 'run' / 'DO_NOT_DEPLOY'
    if target.exists():
        raise SystemExit('冒烟输出已存在，拒绝覆盖')
    base = ROOT / 'models/pretrained/yolo11m-pose.pt'
    if not base.is_file():
        raise SystemExit('预训练权重缺失')
    model = YOLO(str(base))
    model.train(trainer=TrainingOnlyPoseTrainer, data=str(HERE / 'data.yaml'),
                epochs=2, imgsz=640, batch=2, device=0, workers=0,
                val=False, amp=False, plots=False, cache=False,
                fliplr=0.0, mosaic=0.0, degrees=0.0, scale=0.0,
                project=str(HERE / 'run'), name='DO_NOT_DEPLOY', exist_ok=False,
                save=True, save_period=-1, verbose=False)
    checkpoint = target / 'weights/last.pt'
    if not checkpoint.is_file():
        raise SystemExit('未生成训练检查权重')
    net = YOLO(str(checkpoint))
    shape = list(net.model.kpt_shape)
    if net.task != 'pose' or shape != [7, 3] or len(net.names) != 2:
        raise SystemExit(f'训练输出结构不符合预期: task={net.task}, keypoints={shape}, names={net.names}')
    result = {'status':'训练代码冒烟通过，不可部署，不是模型效果验收',
              'task':net.task, 'keypoints':shape, 'classes':net.names,
              'epochs':2, 'imgsz':640, 'batch':2, 'samples':12,
              'validation':'禁用；没有独立验证集或测试集',
              'checkpoint':str(checkpoint), 'device':torch.cuda.get_device_name(0)}
    (HERE/'冒烟结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('SMOKE_RESULT='+json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
