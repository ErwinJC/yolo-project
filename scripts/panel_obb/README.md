# 测试仪面板 YOLO OBB 微调

## 目标与标注范围

以用户提供的红框为准，把**整块耐压泄漏电流测试仪面板**作为一个目标：
类别 `0: control_panel`，包含金属外框、屏幕、按钮、接线端和上方灯柱所在区域。
箱体侧壁、旁边的蓝色仪器、调压器、地面和鞋不属于目标。

这一步输出面板的位置、旋转框和置信度。按钮没有单独分类，屏幕读数没有识别。

用户示例已保存在 `reports/panel_obb_20261211/user_reference.jpg`。

## 数据流与技术原理

```text
11.37 秒原视频（4K，683 帧）
    │ 按原始帧号均匀抽取，不补帧
    ▼
200 张 3840×2160 JPEG + manifest.json
    │ 两张参考图四角 → SIFT 特征匹配 → RANSAC 平面单应变换
    ▼
200 份可编辑 LabelMe 多边形 + YOLO OBB 四点标签
    │ 逐图看叠框图，检查目标、边缘出画和反光
    ▼
130 train / 25 val / 25 test / 20 隔离帧
    │ 从本地 yolo11n-obb.pt 预训练权重微调
    ▼
最佳权重 best.pt → 留出图评估 → 原视频推理预览
```

**SIFT** 从标签文字、开关、面板纹理中寻找在旋转和缩放后仍可匹配的点。
**RANSAC** 排除误匹配，用剩余点估计平面单应矩阵 `H`，把参考图面板四角映射到目标图。
直接匹配参考图可避免逐帧累计漂移。警灯高于面板平面，估计 `H` 时主要使用面板下部纹理。
这只用于辅助标注；训练后的 YOLO 不依赖参考图、SIFT 或视频追踪。

**OBB** 是可旋转的矩形。标签每行格式：

```text
0 x1 y1 x2 y2 x3 y3 x4 y4
```

坐标按原图宽高归一化：`x_norm=x_pixel/3840`，`y_norm=y_pixel/2160`。
例如横坐标 960 像素对应 `0.25`。Ultralytics 内部把四点拟合成中心、宽高和旋转角。
官方格式参考：[Ultralytics OBB 数据格式](https://docs.ultralytics.com/datasets/obb/)。

透视下真实面板通常是梯形，因此 OBB 不能完全沿四条实际边缘贴合。
预览中**青线是可见面板多边形，绿线是训练用四点拟合后的旋转矩形**。
面板出画时先与画面边界求交；若可见部分超过四角，YOLO 标签使用面积最大的四点近似，
完整可见多边形仍保存在 LabelMe 和 `annotation_records.json` 中。
不能把 OBB 输出四角直接当成面板物理四角或机器人按键坐标。

## 文件与入口

```text
scripts/panel_obb/
├── prepare.py       # 视频顺序解码、抽帧、哈希和时间戳清单
├── annotate.py      # 参考四角匹配、可见区域标签、叠框质检图
├── finalize.py      # 数据检查、时间分段和训练配置
├── train.py         # 微调、最佳权重校验、val/test 评估
├── predict.py       # 图片/目录/视频推理，输出旋转框和预览
└── README.md

dataset/panel_obb_200/
├── images/{all,train,val,test}/
├── labels/{all,train,val,test}/
├── labelme/                 # LabelMe 可编辑文件
├── previews/                # 200 张逐图叠框预览
├── manifest.json            # 原视频哈希、帧号、时间、图片哈希
├── annotation_records.json  # 平面四角、可见多边形、匹配质量
├── audit.json               # 数据检查、集合成员和目视检查记录
└── data.yaml

reports/panel_obb_20261211/
├── user_reference.jpg
├── anchors.json
├── annotation_examples.jpg
├── annotation_qa/           # 8 张拼图覆盖全部 200 张
├── visual_review.json       # 助手逐图检查记录，不冒充人工独立审核
├── train.log
└── 训练与验证报告.md

runs/panel_obb/panel_200_v1/
├── weights/{best,last}.pt
├── results.csv
├── args.yaml
├── eval_val/
├── eval_test/
└── evaluation.json
```

图片划分使用硬链接节约磁盘；修改划分目录中的图片会同时改变原图，请编辑标签时另存版本。
`finalize.py` 检查原图哈希、重复、图片标签配对、类别、四点范围和凸性。

## 训练配置与划分依据

| 项目 | 本轮设置 | 作用 |
|---|---|---|
| 基模 | 本地 `yolo11n-obb.pt` | 在已有视觉特征上学习面板，避免从零训练 |
| 类别 | `control_panel` | 一个面板只标一个框 |
| 训练分辨率 | 960 | 把 4K 图缩放到训练尺寸，原始图片保留 |
| Batch | 8 | 每次处理 8 张，适合本轮 RTX 3090 Ti |
| Epochs | 最多 100，patience=25 | 验证指标长时间不改善时提前停止 |
| 优化器 | AdamW，初始学习率 0.001 | 用小步长更新预训练参数 |
| 数据增强 | 旋转 ±35°、缩放、亮度、少量 Mosaic | 增加画面变化；不能代替真实新场景 |

帧 `1–130` 用于训练，`141–165` 用于验证，`176–200` 用于最终测试。
`131–140`、`166–175` 共 20 张作为时间隔离区，保留标注但不参与本轮训练或评估。
隔离区约半秒，减少直接相邻画面的影响，**不能让同一视频变成独立场景**。
验证集用于挑选 `best.pt`，测试集只在训练结束后评估，不用于重新选择本轮参数。

## 运行方法

以下命令在可访问 NVIDIA 设备的终端执行；Codex 沙箱内可能看不到 GPU。

```bash
cd /home/jing/project/Yolo-project

# 查看本轮审核和评估结果
cat dataset/panel_obb_200/audit.json
cat runs/panel_obb/panel_200_v1/evaluation.json

# 在新图片目录上推理；输出目录必须尚不存在
python3 scripts/panel_obb/predict.py \
  --weights runs/panel_obb/panel_200_v1/weights/best.pt \
  --source /你的新图片目录 \
  --output reports/panel_new_images_v1 \
  --device 0 --imgsz 960 --conf 0.5

# 从现有面板权重继续一轮微调；新数据需先审核并更新 data.yaml
python3 scripts/panel_obb/train.py \
  --model runs/panel_obb/panel_200_v1/weights/best.pt \
  --data dataset/panel_obb_200/data.yaml \
  --name panel_200_v2 --epochs 100 --device 0
```

第一次重建流程时，可分别调用：

```bash
python3 scripts/panel_obb/prepare.py \
  --video 面板/d30f67d8e296b1faa487ff855427f84a_raw.mp4 \
  --output dataset/panel_obb_200_rebuild --count 200
python3 scripts/panel_obb/annotate.py \
  --data dataset/panel_obb_200_rebuild \
  --anchors reports/panel_obb_20261211/anchors.json \
  --report reports/panel_obb_rebuild_qa
# 查看全部叠框图，记录实际检查结果后，再运行 finalize.py。
```

参考四角只适用于当前视频和当前抽帧索引。更换视频必须重新选参考帧和四角。
各入口拒绝覆盖已有结果，重新运行应使用新目录或新训练名称。

## 如何判断效果与当前限制

1. 数据层：应有 200 张不同原始帧、200 份单类别标签；`audit.json` 为 `passed`。
2. 模型层：输出 task 为 `obb`，类别为 `{0: control_panel}`，权重可以重新加载。
3. 评估层：`evaluation.json` 分别记录验证集和留出测试集指标。
4. 视觉层：查看推理图中是否仅有一个框、是否包住目标面板、是否误检相邻设备。

`mAP50` 衡量较宽松重叠要求下的检测，`mAP50_95` 综合更严格的定位要求。
本版本 Ultralytics OBB 评估使用旋转框 ProbIoU。数值不等于真实现场逐帧成功率。
原视频回放包含训练素材，只是流程和画面效果检查，不能当独立测试。

原视频 `conf=0.25` 的回放在 4 帧出现了低置信度背景误检，置信度为 0.29–0.41；
目标面板置信度均高于 0.939。默认推理阈值设为 `0.5`，并再次检查验证图片和完整视频。
两次视频结果分别保存到 `video_prediction` 与 `video_prediction_conf050`，不隐藏首次误检。
这个阈值来自本轮素材，换相机或换光照时需要重新检查召回和误检。

目前只有同一台设备的一段短视频，没有独立拍摄批次，也没有不含目标的负样本。
下一优先级是补拍新机位、新距离、不同照明，以及只出现相邻仪器的背景画面；
独立标注和评估后，再判断是否适合实际识别使用。

如果 CUDA 不可用，先检查 `nvidia-smi` 与 `torch.cuda.is_available()`；
数据或标签数量不一致时先查 `manifest.json` 和文件名，不应跳过审核直接训练。
