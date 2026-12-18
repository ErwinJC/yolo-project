#!/usr/bin/env python3
"""微调单类别测试仪面板 YOLO11 OBB；完成后显式评估最佳权重。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/panel-yolo-config")
os.environ["YOLO_AUTOINSTALL"] = "false"

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/panel_obb_200/data.yaml"))
    parser.add_argument("--model", type=Path, default=Path("yolo11n-obb.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="panel_200_v1")
    args = parser.parse_args()
    audit = json.loads((args.data.parent / "audit.json").read_text())
    if audit["status"] != "passed" or audit["images"] != 200:
        raise ValueError("数据审核未通过")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("指定 GPU 但 CUDA 不可用；请在可访问 NVIDIA 设备的环境运行")
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    torch.set_num_threads(8)
    project = Path("runs/panel_obb").resolve()
    if (project / args.name).exists():
        raise FileExistsError(f"训练目录已存在：{project / args.name}")
    model = YOLO(str(args.model.resolve()))
    if model.task != "obb":
        raise ValueError("基模不是 OBB 模型")
    model.train(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=4,
        project=str(project), name=args.name, exist_ok=False,
        seed=42, deterministic=True, optimizer="AdamW", lr0=.001,
        lrf=.01, cos_lr=True, patience=25, warmup_epochs=3,
        # 面板方向变化较大，适度旋转和缩放；不改原始标签语义。
        degrees=35, translate=.1, scale=.35, shear=0, perspective=0,
        fliplr=.5, flipud=.1, mosaic=.3, close_mosaic=15, mixup=0,
        hsv_h=.015, hsv_s=.3, hsv_v=.3,
        amp=False, cache=False, plots=True, save=True, save_period=-1,
    )
    save_dir = project / args.name
    best_path = save_dir / "weights/best.pt"
    best = YOLO(str(best_path))
    if best.task != "obb" or best.names != {0: "control_panel"}:
        raise ValueError(f"输出模型类别错误：{best.task}, {best.names}")
    result = {"status": "trained_single_video_candidate", "weights": str(best_path),
              "sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
              "task": best.task, "names": best.names,
              "base_model": str(args.model.resolve()),
              "device": torch.cuda.get_device_name(0) if args.device != "cpu" else "cpu",
              "split_counts": audit["split_counts"], "independent_scene_validation": False,
              "evaluation": {}}
    # 验证集用于选权重；测试集只在训练结束后评估一次。
    for split in ["val", "test"]:
        metrics = best.val(data=str(args.data.resolve()), split=split,
                           imgsz=args.imgsz, batch=args.batch, device=args.device,
                           workers=2, plots=True, project=str(save_dir),
                           name=f"eval_{split}", exist_ok=False)
        result["evaluation"][split] = {
            "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        }
    (save_dir / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("PANEL_RESULT=" + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
