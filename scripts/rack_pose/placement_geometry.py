#!/usr/bin/env python3
"""仅计算候选几何位置；不连接 ROS、不生成控制指令、不进行碰撞验收。"""
import argparse
import json
import math
from pathlib import Path


def vec(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'{name} 必须是三维坐标')
    result = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f'{name} 必须是有限数值')
    return result


def unit(value, name):
    value = vec(value, name)
    length = math.sqrt(sum(v*v for v in value))
    if length < 1e-9:
        raise ValueError(f'{name} 不能是零向量')
    return tuple(v/length for v in value)


def candidate(data, diameter_m):
    diameter_m = float(diameter_m)
    if not math.isfinite(diameter_m) or diameter_m <= 0:
        raise ValueError('杆径必须为正的有限数值，单位为米')
    frame = data.get('frame_id')
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError('必须说明两个横梁端点共同使用的坐标系 frame_id')
    results = {}
    for side in ('left', 'right'):
        beam = data[side]
        a, b = vec(beam['endpoint_a_m'], side + '.endpoint_a_m'), vec(beam['endpoint_b_m'], side + '.endpoint_b_m')
        if math.sqrt(sum((x-y)**2 for x,y in zip(a,b))) < 1e-6:
            raise ValueError(side + ' 的横梁端点重合')
        normal = unit(beam['surface_normal'], side + '.surface_normal')
        midpoint = tuple((x+y)/2 for x,y in zip(a,b))
        center = tuple(x + diameter_m/2*n for x,n in zip(midpoint, normal))
        results[side] = {'surface_midpoint_m': midpoint, 'rod_axis_point_m': center}
    left, right = results['left']['rod_axis_point_m'], results['right']['rod_axis_point_m']
    direction = tuple(r-l for l,r in zip(left,right))
    axis = unit(direction, '两侧目标点连线')
    center = tuple((l+r)/2 for l,r in zip(left,right))
    return {'status': '未验收的几何候选，不得直接用于控制', 'frame_id': frame, 'rod_diameter_m': diameter_m, 'target': results,
            'rod_center_m': center, 'rod_axis_left_to_right': axis,
            'support_spacing_m': math.sqrt(sum(v*v for v in direction)),
            'limitations': '输入须为同一坐标系下真实横梁上表面中心线两端和朝外法向；未检查精度、同步、水平、尺寸、碰撞、稳定性或控制参考点。'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, help='左右横梁端点与上表面法向 JSON')
    p.add_argument('--rod-diameter-m', required=True, type=float)
    args = p.parse_args()
    print(json.dumps(candidate(json.loads(Path(args.input).read_text(encoding='utf-8')), args.rod_diameter_m), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
