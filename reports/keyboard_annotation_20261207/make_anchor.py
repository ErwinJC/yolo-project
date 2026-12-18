import cv2, json, sys
import numpy as np
from osam import apis, types

IMGDIR = '/home/jing/project/Yolo-project/dataset/keyboard_obb_1000/images/train'
FRAME = 875
POINTS = {'key_left': (554, 477), 'key_down': (654, 478), 'key_right': (753, 478), 'key_up': (650, 386)}


def order_cyclic(pts):
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    # rotate so first point is the most top-left
    score = pts[:, 0] + pts[:, 1]
    i = int(np.argmin(score))
    return np.roll(pts, -i, axis=0)


def main():
    img = cv2.imread(f'{IMGDIR}/keyboard_{FRAME:04d}.png')
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = apis.generate(types.GenerateRequest(model='sam2:latest', image=rgb))
    emb = r.image_embedding
    quads = {}
    vis = img.copy()
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255)]
    for (name, (x, y)), col in zip(POINTS.items(), colors):
        resp = apis.generate(types.GenerateRequest(
            model='sam2:latest', image_embedding=emb,
            prompt=types.Prompt(points=np.array([[x, y]], float), point_labels=np.array([1]))))
        a = resp.annotations[0]
        ys, xs = np.nonzero(a.mask)
        ys = ys + a.bounding_box.ymin
        xs = xs + a.bounding_box.xmin
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        q = order_cyclic(cv2.boxPoints(rect))
        quads[name] = q.tolist()
        print(name, a.bounding_box, 'area', int(a.mask.sum()), q.round(1).tolist())
        cv2.polylines(vis, [q.astype(np.int32)], True, col, 2)
    out = {'frame': FRAME, 'quads': quads,
           'points': {k: list(v) for k, v in POINTS.items()}}
    json.dump(out, open('/home/jing/project/Yolo-project/reports/keyboard_annotation_20261207/anchor_0875.json', 'w'), indent=2)
    cv2.imwrite('/home/jing/project/Yolo-project/reports/keyboard_annotation_20261207/anchor_0875.png', vis)


if __name__ == '__main__':
    main()
