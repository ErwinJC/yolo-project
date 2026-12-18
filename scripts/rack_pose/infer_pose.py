#!/usr/bin/env python3
"""对图片运行支架 Pose 推理，输出原图像素坐标；不发送机器人控制命令。"""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import cv2

KEYPOINTS = ('frame_top_front', 'frame_top_rear', 'frame_bottom_rear', 'frame_bottom_front', 'support_0', 'support_1', 'support_2')


def infer(weights, source, output, device, conf, imgsz, point_conf, iou_threshold):
    weights, source, output = Path(weights).resolve(), Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f'输出已存在，拒绝覆盖: {output}')
    if not weights.is_file():
        raise ValueError(f'权重不存在: {weights}')
    if not (0 <= conf <= 1 and 0 <= point_conf <= 1 and 0 <= iou_threshold <= 1 and imgsz > 0):
        raise ValueError('置信度范围应为 [0, 1]，图像尺寸应大于 0')
    allowed = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in allowed) if source.is_dir() else [source]
    if not images or any(not p.is_file() or p.suffix.lower() not in allowed for p in images) or len({p.stem for p in images}) != len(images):
        raise ValueError('输入图片为空、不存在或文件名冲突')
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != 'pose' or list(model.model.kpt_shape) != [7, 3] or model.names != {0: 'left_rack', 1: 'right_rack'}:
        raise ValueError('模型必须是支架两类别七关键点 Pose')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pose-infer-', dir=output.parent) as temp:
        tmp = Path(temp)
        (tmp / 'images').mkdir()
        results = []
        for image in images:
            frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f'图片无法读取: {image}')
            r = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou_threshold, device=device, verbose=False, save=False)[0]
            dets = []
            boxes = r.boxes.data.cpu().numpy()
            keypoints = r.keypoints.data.cpu().numpy() if r.keypoints is not None else []
            if len(boxes) != len(keypoints):
                raise ValueError(f'检测框与关键点数量不一致: {image}')
            for box, pts in zip(boxes, keypoints):
                x1, y1, x2, y2, score, cls = map(float, box[:6])
                if int(cls) not in (0, 1) or len(pts) != 7:
                    raise ValueError(f'模型输出类别或点数异常: {image}')
                name = model.names[int(cls)]
                color = (255, 220, 0) if name == 'left_rack' else (0, 170, 255)
                cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
                cv2.putText(frame, f'{name} {score:.2f}', (max(0, round(x1)), max(18, round(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
                kp = []
                for index, (pname, pt) in enumerate(zip(KEYPOINTS, pts)):
                    x, y, pc = map(float, pt)
                    if not all(math.isfinite(v) for v in (x, y, pc)):
                        raise ValueError(f'非有限关键点值: {image}')
                    kp.append({'index':index, 'name':pname, 'x_px':x, 'y_px':y, 'confidence':pc})
                    if pc >= point_conf and 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                        px, py = round(x), round(y)
                        cv2.circle(frame, (px, py), 4, color, -1)
                        tx, ty = max(0, min(frame.shape[1]-30, px+6)), max(16, min(frame.shape[0]-4, py-4))
                        cv2.putText(frame, f'K{index}', (tx,ty), cv2.FONT_HERSHEY_SIMPLEX, .42, (0,0,0), 3, cv2.LINE_AA)
                        cv2.putText(frame, f'K{index}', (tx,ty), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
                dets.append({'class_id':int(cls), 'class_name':name, 'confidence':score, 'box_xyxy_px':[x1,y1,x2,y2], 'keypoints':kp})
            cv2.putText(frame, 'EXPERIMENTAL / NOT FOR ROBOT CONTROL', (10,frame.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 2, cv2.LINE_AA)
            save_path = tmp/'images'/(image.stem+'.jpg')
            if not cv2.imwrite(str(save_path),frame):
                raise OSError(f'无法写入预览图: {save_path}')
            results.append({'source':str(image), 'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(), 'width':frame.shape[1], 'height':frame.shape[0], 'detections':dets})
        meta={'status':'experimental_unqualified', 'weights':str(weights), 'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
              'device':device,'imgsz':imgsz,'box_confidence_threshold':conf,'point_display_threshold':point_conf,'nms_iou_threshold':iou_threshold,
              'limitations':'输出仅为二维图像坐标，未经独立验证，不可用于机器人控制。','images':results}
        (tmp/'results.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        tmp.rename(output)
    return len(results),sum(len(r['detections']) for r in results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--source',required=True,help='图片或图片目录')
    p.add_argument('--output',required=True,help='新的结果目录，不覆盖')
    p.add_argument('--device',default='cpu')
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--point-conf',type=float,default=.25)
    p.add_argument('--iou',type=float,default=.7,help='同类检测框的非极大值抑制阈值')
    a=p.parse_args();images,boxes=infer(a.weights,a.source,a.output,a.device,a.conf,a.imgsz,a.point_conf,a.iou)
    print(f'已处理 {images} 张图片，输出 {boxes} 个支架检测结果。')


if __name__=='__main__':main()
