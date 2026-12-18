# 智元 X2 绝缘杆检测与双臂协同抓取系统 (YOLO-OBB + RGB-D)

> **测试仪面板识别（2026-12-11）：** 新增按用户红框范围标注的单类别 `control_panel` OBB 流程。抽帧、标注、时间分段、微调与图片/视频推理的使用说明见 [面板模型说明](scripts/panel_obb/README.md)，本轮证据见 [面板实验目录](reports/panel_obb_20261211)。

> **支架识别项目现状（2026-11-29）：** 已新增支架关键点任务的数据处理与采集工具；关键点物理定义、现场数据和支架模型仍待确认与验证。旧文档中的真机性能与闭环表述是历史描述，不代表本次现场验收。具体进展、限制和操作步骤见 [支架识别项目实施记录](reports/支架识别项目实施记录.md)。

本项目用于**智元灵犀 X2 (AgiBot Lingxi X2 Ultra)** 机器人绝缘杆视觉检测与双臂抓取系统开发。
基于**头部前置 RGB-D 相机**与 **Ultralytics YOLO-OBB（Oriented Bounding Box，定向旋转目标检测）**，实现了从数据采集、标注转换、模型微调到真机 36+ FPS 实时端到端闭环检测，并已深度打通接入 [robot-console](file:///home/jing/VLA_reproduce/openpi/x2/X2-omnihand/robot-console) Web 算法控制台。

---

## 🏆 实验验证与核心指标

在 Ubuntu 22.04 + RTX 3090 Ti 上已跑通真机全链路闭环，实测数据如下：

- **单帧端到端耗时**：预处理 0.2ms + 前向推理 4.1ms + 后处理 0.7ms ≈ **5.0ms**
- **真机流式推理帧率**：**36.5 FPS**（实时跟手无拖尾，远快于相机帧率上限）
- **绝缘杆 OBB 检测指标**（120 轮微调实测）：
  - **mAP50**：`99.5%`
  - **Recall（召回率）**：`100%`
  - **平均置信度（Confidence）**：`0.70 ~ 0.85`
  - **抗噪性**：准确过滤桌面孔洞、阴影、反光与杂线干扰，精准锁定细长杆体主轴朝向。

---

## 一、硬件与 ROS 2 话题架构

智元 X2 头部前置相机接口定义：
| 数据流类型 | ROS 2 话题名称 | 规格参数 | 说明 |
| :--- | :--- | :--- | :--- |
| **RGB 图像** | `/aima/hal/sensor/rgbd_head_front/rgb_image` | 1280×720，BGR8，15~30Hz | 头部前置彩色图像流 |
| **RGB 压缩流 (备用)** | `/aima/hal/sensor/rgbd_head_front/rgb_image/compressed` | JPEG 压缩 | 网络带宽受限或远程可视化时使用 |
| **深度图像** | `/aima/hal/sensor/rgbd_head_front/depth_image` | 1280×720，16-bit uint16 (单位: mm) | 已与 RGB 硬件/算法对齐的深度流 |
| **相机内参** | `/aima/hal/sensor/rgbd_head_front/rgb_camera_info` | 包含 fx, fy, cx, cy 针孔内参矩阵 | 用于像素坐标到空间三维坐标投影 |

> [!NOTE]
> **OBB (Oriented Bounding Box，定向旋转边界框)**：
> 针对细长斜置的绝缘杆，传统水平边界框（AABB）会包含大量桌面背景冗余，导致抓取角度歧义。OBB 带有方向角参数（4 顶点），能严密贴合倾斜目标，直接解算绝缘杆的空间长轴朝向向量 $\vec{d}$。

---

## 二、工作空间与项目目录结构

当前工作区已完成组件解耦迁移，`Yolo-project` 位于 `X2-omnihand` 主工作区内，并与上级导航包及控制台前端协同：

```text
/home/jing/VLA_reproduce/openpi/x2/
├── agibot-x2-navigation/          # 智元 X2 底盘导航与传感器驱动核心包 (已上移至此层级)
└── X2-omnihand/                   # 主工作区
    ├── Yolo-project/              # 【本项目】YOLO-OBB 绝缘杆模型开发与微调工程
    │   ├── configs/
    │   │   ├── data.yaml          # YOLO-OBB 数据集配置文件 (已指向当前 dataset/yolo_obb)
    │   │   └── labels.txt         # Labelme 专用预载类别标签定义
    │   ├── scripts/               # 全链路 Python 工具链
    │   │   ├── collect_data_ros2.py           # 头部前置相机 RGB-D 采集工具 (支持空格抓拍与深度图保存)
    │   │   ├── collect_data_usb.py            # 离线 USB 摄像头测试抓拍工具
    │   │   ├── convert_labelme_to_yolo_obb.py # Labelme 多边形标注转 YOLO-OBB 旋转框
    │   │   ├── split_dataset.py               # 数据集 8:2 自动切分工具 (train/val)
    │   │   ├── train_obb_quickstart.py        # YOLO11-OBB 模型微调与验证快速启动脚本
    │   │   ├── infer_images.py                # 离线批量图像检测与弹窗交互预览工具
    │   │   └── infer_realtime_ros2.py         # 头部前置相机实时 YOLO-OBB 推理与三维定位节点
    │   ├── dataset/                       # 数据集主目录
    │   │   ├── raw_100/                   # 原始采集与标注数据
    │   │   │   ├── images/                # RGB 原图 (.jpg) 及 Labelme 标注 (.json)
    │   │   │   ├── depth/                 # 16 位毫米级深度图 (.png)
    │   │   │   ├── meta/                  # 时间戳与相机内参 (.json)
    │   │   │   ├── labels/                # 转换生成的 YOLO-OBB 标签 (.txt)
    │   │   │   └── vis_check/             # 旋转框转换可视化质检图
    │   │   └── yolo_obb/                  # 划分后的标准训练集 (images/train, labels/train)
    │   ├── runs/                          # 训练输出与权重管理
    │   │   ├── insulation_rod/yolo11n_obb_test/weights/best.pt # 最优模型权重
    │   │   └── obb/...                    # Ultralytics 训练过程曲线与混淆矩阵
    │   └── requirements.txt               # 运行环境依赖定义
    ├── robot-console/             # 机器人一体化 Web 控制台 (前端 + Python Bridge)
    │   ├── models/                # 模型仓库目录 (已软链接 Yolo-project 的 best.pt)
    │   ├── bridge/                # Web 后端算法桥接 (已集成 UltralyticsDetector 支持 OBB)
    │   └── .venv-yolo/            # 预装 PyTorch CUDA + Ultralytics 的专用虚拟环境
    └── ...
```

---

## 三、标准作业操作流程 (SOP)

### 第 1 步：进入工程目录与配置环境
```bash
cd /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/Yolo-project

# 可选用 robot-console 现成配置好的 PyTorch+CUDA+Ultralytics 虚拟环境：
source /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/robot-console/.venv-yolo/bin/activate
```

### 第 2 步：真机/仿真数据采集 (ROS 2 Humble)
启动 X2 头部前置相机采集程序：
```bash
python3 scripts/collect_data_ros2.py --target_count 100
```
- **操作方式**：点击弹出窗口，在不同角度/距离（0.8m~1.3m）/光照下，按 **[空格键]** 抓拍单张。
- **存储内容**：自动同步保存 RGB 原图、16 位深度图及拍摄时间戳。满额后按 **[Q]** 退出。

### 第 3 步：快速旋转框标注 (Labelme)
使用 Labelme 对采集样本进行绝缘杆标注：
```bash
labelme dataset/raw_100/images --labels configs/labels.txt
```
- **标注画法**：按 **`Ctrl + N`**（多边形）或拉取旋转矩形，在绝缘杆 4 个端点顺次点击闭合，选择 `insulation_rod` 类别。
- **快捷键**：按 **`D`** 自动保存并切换下一张，按 **`A`** 返回上一张。标完关闭窗口即可。

### 第 4 步：一键转换为 YOLO-OBB 标准格式
```bash
python3 scripts/convert_labelme_to_yolo_obb.py
```
- 自动运用 OpenCV `minAreaRect` 算法，将标注规范化为严格的 4 顶点旋转矩形 `class_id x1 y1 x2 y2 x3 y3 x4 y4`（归一化至 0~1）。
- 在 `dataset/raw_100/vis_check/` 下生成核验图，可直观确认每个框贴合质量。

### 第 5 步：数据集自动切分
```bash
python3 scripts/split_dataset.py --val_ratio 0.2
```
自动构建 Ultralytics 标准目录（80% 训练集，20% 验证集）。

### 第 6 步：模型微调训练 (RTX 3090 Ti)
```bash
python3 scripts/train_obb_quickstart.py --epochs 100 --batch 4
```
- 建议训练 **100 ~ 120 轮**（在 RTX 3090 Ti 上仅需约 30 秒）。
- 权重自动输出至 `runs/insulation_rod/yolo11n_obb_test/weights/best.pt`。

### 第 7 步：独立 ROS 2 实时识别与定位验证
在真机或仿真环境下启动流式识别节点：
```bash
python3 scripts/infer_realtime_ros2.py \
    --weights runs/insulation_rod/yolo11n_obb_test/weights/best.pt \
    --conf 0.25
```
- **画面呈现**：实时绘制绝缘杆贴合旋转框（带主轴朝向与端部中心），左上角展示实时帧率（**30~36+ FPS**）。
- **交互热键**：按 **`S`** 键可截取当前高精检测图，按 **`Q`** 退出。

---

## 四、接入 robot-console Web 算法工作台

微调后的模型已与 `robot-console` 完成无缝联动，可直接在 Web 界面进行多模型切换与实时可视化。

### 1. 权重软链接同步
`robot-console/models/` 目录下已建立软链接指向本工程训练的最优权重：
```bash
# 查看软链接状态
ls -l /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/robot-console/models/best.pt

# 若重训生成了新权重，可通过以下命令一键更新映射：
ln -snf /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/Yolo-project/runs/insulation_rod/yolo11n_obb_test/weights/best.pt \
       /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/robot-console/models/best.pt
```

### 2. 启动控制台体验
在 `robot-console` 目录下分别启动后端与前端服务：
```bash
# 终端 1：启动 Python Bridge 后端
cd /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/robot-console/bridge
./start.sh

# 终端 2：启动 Web 前端服务
cd /home/jing/VLA_reproduce/openpi/x2/X2-omnihand/robot-console
npm run dev
```

### 3. 操作步骤
1. 打开浏览器访问 `http://localhost:5173`。
2. 进入 **「算法工作台 (Algorithm Workbench)」**。
3. 在模型下拉框中选择 **`yolo11n_insulation_rod_obb (PyTorch CUDA - 绝缘杆 OBB 微调)`**。
4. 页面将自动动态加载模型并在前置相机视频流上实时渲染绝缘杆 4 顶点旋转包围框、置信度标签及朝向角度。

---

## 五、关键工程踩坑与避坑指南 (必读)

| 场景 / 问题 | 根本原因 | 最终解决方案 |
| :--- | :--- | :--- |
| **NumPy 2.x 与 ROS 2 冲突**<br>`AttributeError: _ARRAY_API not found` | pip 自动安装了 NumPy 2.x，而 ROS 2 Humble 的 `cv_bridge` 依赖 NumPy 1.x C-API。 | 必须严格锁定 `numpy<2.0.0`（推荐 `1.26.4`）。已在 `requirements.txt` 中固定。 |
| **Qt 平台插件冲突**<br>`Could not load Qt platform plugin "xcb"` | pip 版 `opencv-python` 与 `pyqt5-qt5` 自带私有 Qt 库，与系统原生 Qt 5.15.3 冲突造成核心转储。 | 卸载 pip 版 OpenCV 与 PyQt5，统一使用 Ubuntu 系统原生库（`python3-opencv 4.5.4` 与 `python3-pyqt5 5.15.3`）。 |
| **训练后实时识别不到杆件**<br>`Detected Rods: 0` | 细长目标旋转框回归难度大，且前 20 轮 Mosaic 数据增强打碎了杆件。30 轮欠拟合导致置信度仅 0.1~0.2，被 `--conf 0.25` 过滤。 | 必须训练 **100~150 轮**（3090 Ti 上仅耗时 30s）。120 轮后置信度跃升至 **0.75+**，mAP50 达到 **99.5%**。 |
| **界面不弹窗 / 画面卡死** | ROS 2 时间严格对齐（`ApproximateTimeSynchronizer`）因相机 RGB/Depth 帧率不一致导致回调饿死；且未调用 `cv2.waitKey`。 | 改用**独立高帧率异步刷新 + 空格抓拍瞬时快照缓存**，无相机数据时也调用 `waitKey(30)` 保证窗口秒级弹出。 |
| **OBB 权重输出路径嵌套** | Ultralytics OBB 任务默认强制在工程路径前添加 `runs/obb/`。 | 脚本内置智能候选路径解析，并建立相对软链接 `runs/insulation_rod/yolo11n_obb_test -> ../obb/runs/insulation_rod/yolo11n_obb_test`。 |

---

## 六、下一步演进：双臂协同抓取规划接入

视觉识别打通后，下一步接入机器人控制的技术路线：
1. **主轴方向与中心提取**：
   从 YOLO-OBB 的 4 顶点直接提取长轴单位方向向量 $\vec{d}$ 与图像中心像素坐标 $(u_c, v_c)$。
2. **三维空间抓取点解算**：
   结合对齐深度值 $Z_c$ 及相机外参矩阵 $T_{base}^{camera}$（Camera Extrinsics，相机相对于机器人基座的位姿矩阵），将像素坐标反投影解算为机器人基座坐标系下的双臂抓取点：
   $$P_c = T_{base}^{camera} \cdot K^{-1} \begin{bmatrix} u_c \cdot Z_c \\ v_c \cdot Z_c \\ Z_c \\ 1 \end{bmatrix}$$
   $$P_{left} = P_c + a\vec{d}, \quad P_{right} = P_c - a\vec{d} \quad (a \text{ 为双臂抓取半间距})$$
3. **MoveIt 2 / AimDK 协同抓取动作**：
   将解算出的位姿发布为抓取目标话题，驱动双 OmniHand 灵巧手完成同步水平合拢与平稳抬升。
