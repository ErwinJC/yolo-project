#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
智元灵犀 X2 头部前置相机 - 绝缘杆 YOLO-OBB 实时识别与三维粗定位节点
----------------------------------------------------------------------
功能特点:
1. 订阅 X2 头部前置相机 (/aima/hal/sensor/rgbd_head_front/rgb_image 与 depth_image)
2. 实时运行 Ultralytics YOLO-OBB 模型，预测旋转检测框 (角度/中心/宽高/置信度)
3. 结合深度图自动估算绝缘杆中心点的粗略三维坐标 (X, Y, Z 单位米)
4. OpenCV 实时渲染识别结果与帧率 HUD
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from cv_bridge import CvBridge


class HeadFrontYOLOInference(Node):
    def __init__(self, args):
        super().__init__('x2_head_front_yolo_infer')
        self.args = args
        self.bridge = CvBridge()

        # 加载 YOLO-OBB 模型
        try:
            from ultralytics import YOLO
            import torch
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

            weights_path = args.weights
            if not os.path.exists(weights_path):
                # 尝试候选路径
                candidates = [
                    os.path.join('runs/obb', weights_path),
                    os.path.join(os.getcwd(), weights_path),
                    'runs/insulation_rod/yolo11n_obb_test/weights/best.pt',
                    'runs/obb/runs/insulation_rod/yolo11n_obb_test/weights/best.pt'
                ]
                for cand in candidates:
                    if os.path.exists(cand):
                        weights_path = cand
                        break

            self.model = YOLO(weights_path)
            self.get_logger().info(f"已成功加载 YOLO 模型: {weights_path} (设备: {self.device})")
        except Exception as e:
            self.get_logger().error(f"加载 YOLO 失败: {e}")
            sys.exit(1)

        self.latest_rgb = None
        self.latest_depth = None
        self.camera_intrinsics = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT if args.best_effort else ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            durability=DurabilityPolicy.VOLATILE
        )

        # 订阅内参
        self.sub_info = self.create_subscription(
            CameraInfo,
            args.info_topic,
            self.info_callback,
            10
        )

        # 订阅 RGB
        if args.use_compressed:
            self.sub_rgb = self.create_subscription(
                CompressedImage,
                args.rgb_topic,
                self.compressed_rgb_callback,
                qos
            )
        else:
            self.sub_rgb = self.create_subscription(
                Image,
                args.rgb_topic,
                self.raw_rgb_callback,
                qos
            )

        # 订阅 Depth
        self.sub_depth = self.create_subscription(
            Image,
            args.depth_topic,
            self.depth_callback,
            qos
        )

        self.fps_time = time.time()
        self.fps = 0.0

        self.get_logger().info("=" * 65)
        self.get_logger().info("【头部前置相机 YOLO-OBB 实时识别已启动】")
        self.get_logger().info(f"RGB 话题: {args.rgb_topic}")
        self.get_logger().info(f"Depth 话题: {args.depth_topic}")
        self.get_logger().info(f"置信度阈值: {args.conf}")
        self.get_logger().info("操作提示: 按 [Q 或 ESC] 退出 | 按 [S] 保存当前检测截图")
        self.get_logger().info("=" * 65)

    def info_callback(self, msg: CameraInfo):
        if self.camera_intrinsics is None:
            # 提取 fx, fy, cx, cy
            self.camera_intrinsics = {
                'fx': msg.k[0],
                'fy': msg.k[4],
                'cx': msg.k[2],
                'cy': msg.k[5]
            }

    def raw_rgb_callback(self, msg: Image):
        try:
            self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f"RGB 转换异常: {e}")

    def compressed_rgb_callback(self, msg: CompressedImage):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            self.latest_rgb = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            self.get_logger().warn(f"Compressed 解压异常: {e}")

    def depth_callback(self, msg: Image):
        try:
            if '16UC1' in msg.encoding:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, '16UC1')
            elif '32FC1' in msg.encoding:
                depth_f = self.bridge.imgmsg_to_cv2(msg, '32FC1')
                self.latest_depth = (np.nan_to_num(depth_f, nan=0.0) * 1000.0).astype(np.uint16)
        except Exception:
            pass

    def run_detection(self):
        if self.latest_rgb is None:
            # 必须调用 waitKey，否则 OpenCV 窗口无法在 X11 下创建和渲染
            blank = np.zeros((480, 720, 3), dtype=np.uint8)
            cv2.putText(blank, "Waiting for Camera Topic...", (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            cv2.putText(blank, f"Subscribing: {self.args.rgb_topic}", (50, 230),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(blank, "Please make sure X2 camera driver is running!", (50, 280),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(blank, "[Q or ESC]: Exit", (50, 340),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
            cv2.imshow("X2 Head Front Detection", blank)

            # 终端每 3 秒打印一次状态提示
            now = time.time()
            if not hasattr(self, '_last_warn_time') or (now - self._last_warn_time > 3.0):
                self._last_warn_time = now
                self.get_logger().info(f"[等待相机] 尚未接收到话题 '{self.args.rgb_topic}' 数据，请确认相机节点已启动！")

            return cv2.waitKey(30) & 0xFF

        frame = self.latest_rgb.copy()
        h, w = frame.shape[:2]

        # 运行 YOLO-OBB 推理
        results = self.model.predict(
            source=frame,
            conf=self.args.conf,
            imgsz=self.args.imgsz,
            device=self.device,
            verbose=False
        )

        res = results[0]
        detected_rods = 0

        # 判断是否为 OBB 预测输出
        if hasattr(res, 'obb') and res.obb is not None and len(res.obb) > 0:
            boxes = res.obb
            # boxes.xyxyxyxy: [N, 4, 2] 旋转框四个顶点
            corners_list = boxes.xyxyxyxy.cpu().numpy().astype(np.int32)
            confs = boxes.conf.cpu().numpy()
            clses = boxes.cls.cpu().numpy()

            detected_rods = len(corners_list)

            for i in range(detected_rods):
                pts = corners_list[i]  # 4 顶点
                conf = confs[i]
                cls_id = int(clses[i])
                cls_name = self.model.names.get(cls_id, str(cls_id))

                # 绘制旋转多边形框
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

                # 计算多边形中心点
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

                # 计算杆件长宽及角度
                edge1 = np.linalg.norm(pts[0] - pts[1])
                edge2 = np.linalg.norm(pts[1] - pts[2])
                length = max(edge1, edge2)

                # 结合深度图获取中心点三维空间坐标
                z_str = ""
                if self.latest_depth is not None and 0 <= cy < self.latest_depth.shape[0] and 0 <= cx < self.latest_depth.shape[1]:
                    # 取中心 5x5 区域中值深度以抗噪
                    patch = self.latest_depth[max(0, cy-2):min(h, cy+3), max(0, cx-2):min(w, cx+3)]
                    valid_depths = patch[patch > 200]
                    if len(valid_depths) > 0:
                        z_mm = float(np.median(valid_depths))
                        z_m = z_mm / 1000.0
                        if self.camera_intrinsics:
                            fx, fy = self.camera_intrinsics['fx'], self.camera_intrinsics['fy']
                            cx_cam, cy_cam = self.camera_intrinsics['cx'], self.camera_intrinsics['cy']
                            x_m = (cx - cx_cam) * z_m / fx
                            y_m = (cy - cy_cam) * z_m / fy
                            z_str = f" Pos:({x_m:.2f},{y_m:.2f},{z_m:.2f})m"
                        else:
                            z_str = f" Z:{z_m:.2f}m"

                label = f"{cls_name} {conf:.2f} L:{int(length)}px{z_str}"
                cv2.putText(frame, label, (pts[0][0], max(15, pts[0][1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 帧率与状态 HUD
        now = time.time()
        dt = now - self.fps_time
        self.fps_time = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

        hud = f"Detected Rods: {detected_rods} | FPS: {self.fps:.1f}"
        cv2.putText(frame, hud, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("X2 Head Front Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            save_name = f"detection_{int(time.time())}.jpg"
            cv2.imwrite(save_name, frame)
            self.get_logger().info(f"已保存检测结果图像: {save_name}")
        return key


def main():
    parser = argparse.ArgumentParser(description="智元 X2 头部前置相机 YOLO-OBB 实时识别")
    parser.add_argument('--weights', type=str, default='yolo11n-obb.pt', help="模型权重文件路径")
    parser.add_argument('--rgb_topic', type=str, default='/aima/hal/sensor/rgbd_head_front/rgb_image', help="RGB 话题")
    parser.add_argument('--depth_topic', type=str, default='/aima/hal/sensor/rgbd_head_front/depth_image', help="深度话题")
    parser.add_argument('--info_topic', type=str, default='/aima/hal/sensor/rgbd_head_front/rgb_camera_info', help="内参话题")
    parser.add_argument('--conf', type=float, default=0.25, help="置信度阈值")
    parser.add_argument('--imgsz', type=int, default=1024, help="推理输入尺寸")
    parser.add_argument('--use_compressed', action='store_true', help="使用压缩图像流")
    parser.add_argument('--best_effort', action='store_true', help="使用 BEST_EFFORT QoS")
    args = parser.parse_args()

    rclpy.init()
    node = HeadFrontYOLOInference(args)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            key = node.run_detection()
            if key in [ord('q'), 27]:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
