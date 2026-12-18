#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
X2 机器人头部双目相机 (Stereo) 同步数据采集工具 (ROS 2 Humble)
功能：
1. 同时精确同步订阅左目 (Left) 与右目 (Right) 相机图像及内参。
2. 左目图像直接保存至 images/ 目录，完美适配后续 YOLO-OBB 的标注与模型微调；
3. 右目图像同步保存至 right/ 目录，用于后续双目立体匹配、视差计算与三维定位；
4. 提供 OpenCV 实时双目拼接预览窗口，按 [空格键] 拍照，按 [Q] 退出。
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
import message_filters


class StereoDataCollector(Node):
    def __init__(self, args):
        super().__init__('x2_stereo_data_collector')
        self.args = args
        self.bridge = CvBridge()

        # 目录结构规划
        # images/ -> 左目图像 (直接用于 YOLO 标注与训练)
        # right/  -> 右目图像 (用于双目视差与三维定位)
        # meta/   -> 左右目内参及同步时间戳元数据
        self.save_dir = os.path.abspath(args.output_dir)
        self.left_img_dir = os.path.join(self.save_dir, 'images')
        self.right_img_dir = os.path.join(self.save_dir, 'right')
        self.meta_dir = os.path.join(self.save_dir, 'meta')

        for d in [self.left_img_dir, self.right_img_dir, self.meta_dir]:
            os.makedirs(d, exist_ok=True)

        self.target_count = args.target_count
        self.current_count = self._get_starting_index()

        self.latest_left = None
        self.latest_right = None
        self.latest_timestamp_left = None
        self.latest_timestamp_right = None

        self.left_camera_info = None
        self.right_camera_info = None
        self.flash_feedback = 0

        # 相机内参订阅 (左右目)
        self.sub_left_info = self.create_subscription(
            CameraInfo,
            args.left_info_topic,
            self.left_cam_info_callback,
            10
        )
        self.sub_right_info = self.create_subscription(
            CameraInfo,
            args.right_info_topic,
            self.right_cam_info_callback,
            10
        )

        # 左右目图像时间同步订阅
        self.sub_left_img = message_filters.Subscriber(self, Image, args.left_topic)
        self.sub_right_img = message_filters.Subscriber(self, Image, args.right_topic)

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.sub_left_img, self.sub_right_img],
            queue_size=30,
            slop=args.slop
        )
        self.ts.registerCallback(self.sync_callback)

        self.get_logger().info("=" * 65)
        self.get_logger().info("【双目相机数据采集节点已启动】")
        self.get_logger().info(f"左目话题 (YOLO识别主图): {args.left_topic}")
        self.get_logger().info(f"右目话题 (双目立体对齐): {args.right_topic}")
        self.get_logger().info(f"左目保存目录: {self.left_img_dir}")
        self.get_logger().info(f"右目保存目录: {self.right_img_dir}")
        self.get_logger().info(f"当前进度: 已存 {self.current_count} 张 | 目标采集: {self.target_count} 张")
        self.get_logger().info("操作提示: 聚焦在 OpenCV 预览窗口，按 [空格键] 拍照，按 [Q] 退出")
        self.get_logger().info("=" * 65)

    def _get_starting_index(self):
        """扫描已有文件，支持断点继续采集"""
        if not os.path.exists(self.left_img_dir):
            return 0
        existing = [f for f in os.listdir(self.left_img_dir) if f.startswith('frame_') and f.endswith('.jpg')]
        if not existing:
            return 0
        indices = []
        for f in existing:
            try:
                idx = int(f.split('_')[1].split('.')[0])
                indices.append(idx)
            except ValueError:
                pass
        return max(indices) if indices else 0

    def _parse_camera_info(self, msg: CameraInfo):
        return {
            'width': msg.width,
            'height': msg.height,
            'k': list(msg.k),
            'd': list(msg.d),
            'r': list(msg.r),
            'p': list(msg.p),
            'distortion_model': msg.distortion_model
        }

    def left_cam_info_callback(self, msg: CameraInfo):
        if self.left_camera_info is None:
            self.left_camera_info = self._parse_camera_info(msg)
            info_file = os.path.join(self.meta_dir, 'left_camera_info.json')
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(self.left_camera_info, f, indent=2, ensure_ascii=False)
            self.get_logger().info(f"已保存左目相机内参: {info_file}")

    def right_cam_info_callback(self, msg: CameraInfo):
        if self.right_camera_info is None:
            self.right_camera_info = self._parse_camera_info(msg)
            info_file = os.path.join(self.meta_dir, 'right_camera_info.json')
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(self.right_camera_info, f, indent=2, ensure_ascii=False)
            self.get_logger().info(f"已保存右目相机内参: {info_file}")

    def sync_callback(self, left_msg: Image, right_msg: Image):
        try:
            # 统一转为 BGR 格式 (兼容 bgr8, rgb8, mono8)
            left_img = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='bgr8')
            right_img = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='bgr8')

            self.latest_left = left_img
            self.latest_right = right_img
            self.latest_timestamp_left = left_msg.header.stamp.sec + left_msg.header.stamp.nanosec * 1e-9
            self.latest_timestamp_right = right_msg.header.stamp.sec + right_msg.header.stamp.nanosec * 1e-9

        except CvBridgeError as e:
            self.get_logger().warn(f"双目图像转换异常: {e}")

    def capture_frame(self):
        if self.latest_left is None or self.latest_right is None:
            self.get_logger().warn("尚未收到有效的同步双目图像，请检查双目相机驱动是否正常发布！")
            return False

        self.current_count += 1
        frame_name = f"frame_{self.current_count:04d}"

        # 1. 保存左目图像 (用于 YOLO 识别训练，放入 images/ 目录)
        left_path = os.path.join(self.left_img_dir, f"{frame_name}.jpg")
        cv2.imwrite(left_path, self.latest_left, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # 2. 保存右目图像 (用于双目视差匹配与立体测距，放入 right/ 目录)
        right_path = os.path.join(self.right_img_dir, f"{frame_name}.jpg")
        cv2.imwrite(right_path, self.latest_right, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # 3. 保存元信息与时间戳对比
        meta_path = os.path.join(self.meta_dir, f"{frame_name}.json")
        frame_meta = {
            'index': self.current_count,
            'frame_name': frame_name,
            'timestamp_left': self.latest_timestamp_left,
            'timestamp_right': self.latest_timestamp_right,
            'time_diff_ms': abs(self.latest_timestamp_left - self.latest_timestamp_right) * 1000.0,
            'left_shape': list(self.latest_left.shape),
            'right_shape': list(self.latest_right.shape)
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(frame_meta, f, indent=2, ensure_ascii=False)

        self.flash_feedback = 10  # 画面闪烁绿框提示
        self.get_logger().info(f"[成功抓拍双目第 {self.current_count}/{self.target_count} 组] -> {left_path} | {right_path}")

        if self.current_count >= self.target_count:
            self.get_logger().info(f"恭喜！已完成预定 {self.target_count} 组双目样本采集！")
        return True

    def render_preview(self):
        if self.latest_left is None or self.latest_right is None:
            blank = np.zeros((480, 720, 3), dtype=np.uint8)
            cv2.putText(blank, "Waiting for ROS2 Stereo Topics...", (60, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            cv2.imshow("X2 Stereo Collector", blank)
            return

        # 预览画面缩放与左右拼接
        h, w = 360, 480
        left_disp = cv2.resize(self.latest_left, (w, h))
        right_disp = cv2.resize(self.latest_right, (w, h))
        combined = np.hstack([left_disp, right_disp])

        # 状态 HUD 标注
        status_text = f"Collected: {self.current_count}/{self.target_count}"
        color = (0, 255, 0) if self.current_count >= self.target_count else (0, 255, 255)
        cv2.putText(combined, status_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(combined, "[SPACE]: Capture Both  |  [Q]: Quit", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # 左右相机标识
        cv2.putText(combined, "LEFT Camera (YOLO Detection)", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(combined, "RIGHT Camera (Stereo Match)", (w + 20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)

        # 拍照成功绿框反馈
        if self.flash_feedback > 0:
            cv2.rectangle(combined, (0, 0), (combined.shape[1], combined.shape[0]), (0, 255, 0), 10)
            self.flash_feedback -= 1

        cv2.imshow("X2 Stereo Collector", combined)


def main():
    parser = argparse.ArgumentParser(description="X2 绝缘杆双目相机数据同步采集工具")
    parser.add_argument(
        '--left_topic',
        type=str,
        default='/aima/hal/sensor/stereo_head_front_left/rgb_image',
        help="双目左相机图像话题 (默认智元 X2: /aima/hal/sensor/stereo_head_front_left/rgb_image)"
    )
    parser.add_argument(
        '--right_topic',
        type=str,
        default='/aima/hal/sensor/stereo_head_front_right/rgb_image',
        help="双目右相机图像话题 (默认智元 X2: /aima/hal/sensor/stereo_head_front_right/rgb_image)"
    )
    parser.add_argument(
        '--left_info_topic',
        type=str,
        default='/aima/hal/sensor/stereo_head_front_left/camera_info',
        help="左目相机内参话题"
    )
    parser.add_argument(
        '--right_info_topic',
        type=str,
        default='/aima/hal/sensor/stereo_head_front_right/camera_info',
        help="右目相机内参话题"
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='dataset/raw_100',
        help="保存数据的目标目录"
    )
    parser.add_argument(
        '--target_count',
        type=int,
        default=100,
        help="计划采集的目标样本数 (默认 100 组)"
    )
    parser.add_argument(
        '--slop',
        type=float,
        default=0.05,
        help="双目时间戳允许最大偏差秒数 (双目通常硬件触发同频，默认 0.05s)"
    )

    args = parser.parse_args()

    rclpy.init()
    node = StereoDataCollector(args)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            node.render_preview()
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # 空格键拍照
                node.capture_frame()
            elif key == ord('q') or key == 27:  # Q 或 ESC 退出
                node.get_logger().info("用户退出采集...")
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
