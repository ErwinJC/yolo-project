#!/usr/bin/env python3
"""只对训练图片比较标注和识别输出，不是独立验证。"""
import argparse
import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent


def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default=str(HERE/'inference_train/results.json'))
    parser.add_argument('--output',default=str(HERE/'训练图片拟合检查.json'))
    args=parser.parse_args()
    prediction=json.loads(Path(args.results).read_text(encoding='utf-8'))
    rows=[];all_errors=[]
    for image in prediction['images']:
        label=HERE/'dataset/labels/train'/(Path(image['source']).stem+'.txt')
        truths=[]
        for line in label.read_text(encoding='utf-8').splitlines():
            v=list(map(float,line.split()));w,h=image['width'],image['height'];cx,cy,bw,bh=v[1]*w,v[2]*h,v[3]*w,v[4]*h
            truths.append({'class_id':int(v[0]),'box':[cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],
                           'points':[(v[5+3*i]*w,v[6+3*i]*h,int(v[7+3*i])) for i in range(7)]})
        available=set(range(len(image['detections'])));matched=[]
        for gt in truths:
            candidates=[(iou(gt['box'],image['detections'][j]['box_xyxy_px']),j) for j in available if image['detections'][j]['class_id']==gt['class_id']]
            if not candidates:continue
            overlap,j=max(candidates)
            if overlap<.5:continue
            available.remove(j);det=image['detections'][j];errors=[]
            for expected,pred in zip(gt['points'],det['keypoints']):
                if expected[2]>0 and pred['confidence']>=.25:
                    errors.append(math.hypot(pred['x_px']-expected[0],pred['y_px']-expected[1]))
            all_errors.extend(errors)
            matched.append({'class_id':gt['class_id'],'iou':round(overlap,4),'confidence':round(det['confidence'],4),
                            'keypoint_errors_px':[round(v,2) for v in errors]})
        rows.append({'image':Path(image['source']).name,'ground_truth_instances':len(truths),'detections':len(image['detections']),'matches_iou_ge_0_5':len(matched),'matched':matched})
    summary={'status':'训练集拟合检查，非独立验证','images':len(rows),'ground_truth_instances':sum(x['ground_truth_instances'] for x in rows),
             'matches_iou_ge_0_5':sum(x['matches_iou_ge_0_5'] for x in rows),'detections':sum(x['detections'] for x in rows),
             'keypoints_compared':len(all_errors),'keypoint_mean_error_px':round(statistics.mean(all_errors),2) if all_errors else None,
             'keypoint_median_error_px':round(statistics.median(all_errors),2) if all_errors else None,
             'box_confidence_threshold':prediction['box_confidence_threshold'],'point_confidence_threshold':.25,
             'warning':'使用训练图片和人工标注，不是独立样本，不能作为泛化、三维定位或机器人控制验收。','frames':rows}
    output=Path(args.output)
    if output.exists():raise SystemExit(f'报告已存在，拒绝覆盖: {output}')
    output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='frames'},ensure_ascii=False))


if __name__=='__main__':main()
