#!/usr/bin/env python3
"""单场景试验训练；禁止作为性能评估或机器人部署模型。"""
import json
import os
from pathlib import Path

os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/rack-pilot-ultralytics')
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class NoValidationPoseTrainer(PoseTrainer):
    def validate(self):
        print('PILOT: 无独立验证数据，跳过验证。', flush=True)
        return {}, 0.0

    def final_eval(self):
        print('PILOT: 不执行最终验证。', flush=True)


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用，试验未运行')
    target = HERE / 'run' / 'DO_NOT_DEPLOY'
    if target.exists():
        raise SystemExit('试验目录已存在，拒绝覆盖')
    model = YOLO(str(ROOT / 'models/pretrained/yolo11m-pose.pt'))
    model.train(trainer=NoValidationPoseTrainer, data=str(HERE / 'data.yaml'),
                epochs=150, imgsz=960, batch=4, device=0, workers=0, val=False,
                amp=False, plots=False, cache=False, fliplr=0.0,
                mosaic=0.2, close_mosaic=20, degrees=10.0, scale=0.3,
                project=str(HERE / 'run'), name='DO_NOT_DEPLOY', exist_ok=False,
                save=True, save_period=-1, verbose=False)
    weights=target/'weights/last.pt'
    if not weights.is_file():raise SystemExit('训练未生成 last.pt')
    model=YOLO(str(weights))
    if model.task!='pose' or list(model.model.kpt_shape)!=[7,3] or len(model.names)!=2:
        raise SystemExit('输出模型结构不符合两类别七点要求')
    result={'status':'single_view_pilot_unqualified','epochs_requested':150,'epochs_completed':int(model.ckpt.get('epoch',-1))+1,
            'imgsz':960,'batch':4,'train_images':12,'scene_count':1,'independent_validation':False,
            'validation':'禁用；没有独立验证集，自动生成的 best.pt 和数值占位不代表性能',
            'weights':str(weights),'task':model.task,'keypoints':list(model.model.kpt_shape),'classes':model.names,
            'device':torch.cuda.get_device_name(0),'warning':'仅供隔离演示，不得部署或用于机器人控制'}
    (HERE/'训练结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('PILOT_RESULT='+json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
