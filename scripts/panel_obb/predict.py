#!/usr/bin/env python3
"""对面板图片或视频推理，保存 OBB 坐标、叠框图片或 MP4。"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/panel-yolo-config")
os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("runs/panel_obb/panel_200_v1/weights/best.pt"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=.5)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.source.exists() or not args.weights.is_file():
        raise FileNotFoundError("输入素材或权重不存在")
    args.output.mkdir(parents=True)
    torch.set_num_threads(8)
    model = YOLO(str(args.weights))
    if model.task != "obb" or model.names != {0: "control_panel"}:
        raise ValueError("权重不是单类别 control_panel OBB")
    is_video = args.source.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    writer = None
    capture = cv2.VideoCapture(str(args.source)) if is_video else None
    fps = capture.get(cv2.CAP_PROP_FPS) if capture is not None else 0
    if capture is not None:
        capture.release()
    records = []
    try:
        results = model.predict(source=str(args.source), imgsz=args.imgsz,
                                conf=args.conf, iou=.5, device=args.device,
                                stream=True, verbose=False)
        for frame_index, result in enumerate(results):
            obb = result.obb.cpu().numpy()
            records.append({"frame": frame_index, "source": str(result.path),
                            "timestamp_seconds": frame_index / fps if fps else None,
                            "confidences": obb.conf.tolist(),
                            "class_ids": obb.cls.astype(int).tolist(),
                            "corners_xy_pixels": obb.xyxyxyxy.tolist()})
            image = result.orig_img.copy()
            for corners, confidence in zip(obb.xyxyxyxy, obb.conf):
                pts = corners.round().astype("int32")
                cv2.polylines(image, [pts], True, (0, 255, 0), 6)
                x, y = pts.min(axis=0)
                cv2.putText(image, f"control_panel {confidence:.2f}",
                            (max(0, int(x)), max(40, int(y))),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
            h, w = image.shape[:2]
            preview = cv2.resize(image, (1280, round(h * 1280 / w)))
            if is_video:
                if writer is None:
                    writer = cv2.VideoWriter(str(args.output / "prediction.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (preview.shape[1], preview.shape[0]))
                    if not writer.isOpened():
                        raise OSError("无法写入 MP4")
                writer.write(preview)
                if frame_index % 60 == 0:
                    cv2.imwrite(str(args.output / f"frame_{frame_index:04d}.jpg"), preview)
            else:
                cv2.imwrite(str(args.output / Path(result.path).name), preview)
    finally:
        if writer is not None:
            writer.release()
    summary = {"weights": str(args.weights.resolve()), "source": str(args.source.resolve()),
               "conf": args.conf, "frames": len(records),
               "frames_with_detection": sum(bool(r["confidences"]) for r in records),
               "frames_with_multiple_detections": sum(len(r["confidences"]) > 1 for r in records),
               "limitation": "Replay of the source video is not an independent performance test.",
               "predictions": records}
    (args.output / "predictions.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "predictions"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
