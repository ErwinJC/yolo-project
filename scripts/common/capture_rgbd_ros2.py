#!/usr/bin/env python3
"""只读采集同步 RGB、16 位深度、相机参数及指定时刻的 TF。"""
import argparse
import json
import time
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


def ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Collector(Node):
    def __init__(self, args):
        super().__init__('rack_rgbd_collector')
        self.args, self.bridge, self.info, self.depth_info, self.count = args, CvBridge(), None, None, 0
        self.last_saved = 0.0
        self.root = Path(args.output).resolve()
        if self.root.exists():
            raise ValueError(f'输出目录已存在，拒绝覆盖: {self.root}')
        self.root.mkdir(parents=True)
        for sub in ('images', 'depth', 'meta'):
            (self.root / sub).mkdir()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(CameraInfo, args.info_topic, self.info_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, args.depth_info_topic, self.depth_info_cb, qos_profile_sensor_data)
        self.rgb = message_filters.Subscriber(self, Image, args.rgb_topic, qos_profile=qos_profile_sensor_data)
        self.depth = message_filters.Subscriber(self, Image, args.depth_topic, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([self.rgb, self.depth], 30, args.max_sync_ms / 1000.0)
        self.sync.registerCallback(self.callback)
        self.get_logger().info('只读采集启动；等待同步图像、CameraInfo 和指定时刻 TF。')

    def info_cb(self, msg):
        self.info = msg

    def depth_info_cb(self, msg):
        self.depth_info = msg

    def callback(self, rgb, depth):
        receive_ros_ns = self.get_clock().now().nanoseconds
        if self.count >= self.args.count or time.monotonic() - self.last_saved < self.args.interval:
            return
        rgb_ns, depth_ns = ns(rgb.header.stamp), ns(depth.header.stamp)
        diff_ms = abs(rgb_ns - depth_ns) / 1e6
        info, depth_info = self.info, self.depth_info
        if not rgb_ns or not depth_ns or diff_ms > self.args.max_sync_ms or info is None or depth_info is None:
            self.get_logger().warning('缺少有效时间戳、同步图像或相机参数，跳过。')
            return
        if (not rgb.header.frame_id or info.header.frame_id != rgb.header.frame_id
                or not depth.header.frame_id or depth_info.header.frame_id != depth.header.frame_id):
            self.get_logger().warning('彩色图与 CameraInfo 坐标系缺失或不一致，跳过。')
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.args.target_frame, rgb.header.frame_id, Time.from_msg(rgb.header.stamp), timeout=Duration(seconds=0.0))
            depth_tf = self.tf_buffer.lookup_transform(self.args.target_frame, depth.header.frame_id, Time.from_msg(depth.header.stamp), timeout=Duration(seconds=0.0))
            rgb_array = self.bridge.imgmsg_to_cv2(rgb, desired_encoding='bgr8')
            depth_array = self.bridge.imgmsg_to_cv2(depth, desired_encoding='passthrough')
            if depth.encoding not in ('16UC1', 'mono16') or depth_array.dtype != np.uint16:
                raise ValueError(f'仅支持原始 16 位无符号深度，当前编码 {depth.encoding}；单位需另行核实')
            if ((info.height, info.width) != rgb_array.shape[:2]
                    or (depth_info.height, depth_info.width) != depth_array.shape[:2]):
                raise ValueError('图像和相机参数尺寸不一致')
            if info.k[0] <= 0 or info.k[4] <= 0 or depth_info.k[0] <= 0 or depth_info.k[4] <= 0:
                raise ValueError('相机内参无效')
            n = self.count + 1
            stem = f'frame_{n:06d}'
            image_path, depth_path = self.root / 'images' / (stem + '.png'), self.root / 'depth' / (stem + '.png')
            if not cv2.imwrite(str(image_path), rgb_array) or not cv2.imwrite(str(depth_path), depth_array):
                raise OSError('图片保存失败')
            trans, rot = tf.transform.translation, tf.transform.rotation
            dtrans, drot = depth_tf.transform.translation, depth_tf.transform.rotation
            meta = {'rgb_stamp_ns': rgb_ns, 'depth_stamp_ns': depth_ns, 'sync_diff_ms': diff_ms,
                    'receive_ros_time_ns': receive_ros_ns, 'rgb_source_age_ms': (receive_ros_ns-rgb_ns)/1e6, 'depth_source_age_ms': (receive_ros_ns-depth_ns)/1e6,
                    'rgb_frame_id': rgb.header.frame_id, 'depth_frame_id': depth.header.frame_id,
                    'rgb_encoding': rgb.encoding, 'depth_encoding': depth.encoding, 'depth_unit': '未确认',
                    'camera_info': {'stamp_ns': ns(info.header.stamp), 'frame_id': info.header.frame_id, 'width': info.width, 'height': info.height, 'k': list(info.k), 'd': list(info.d), 'r': list(info.r), 'p': list(info.p), 'distortion_model': info.distortion_model},
                    'depth_camera_info': {'stamp_ns': ns(depth_info.header.stamp), 'frame_id': depth_info.header.frame_id, 'width': depth_info.width, 'height': depth_info.height, 'k': list(depth_info.k), 'd': list(depth_info.d), 'r': list(depth_info.r), 'p': list(depth_info.p), 'distortion_model': depth_info.distortion_model},
                    'depth_alignment': '未确认',
                    'tf': {'target_frame': tf.header.frame_id, 'source_frame': tf.child_frame_id, 'stamp_ns': ns(tf.header.stamp), 'translation_m': [trans.x, trans.y, trans.z], 'rotation_xyzw': [rot.x, rot.y, rot.z, rot.w]},
                    'depth_tf': {'target_frame': depth_tf.header.frame_id, 'source_frame': depth_tf.child_frame_id, 'stamp_ns': ns(depth_tf.header.stamp), 'translation_m': [dtrans.x, dtrans.y, dtrans.z], 'rotation_xyzw': [drot.x, drot.y, drot.z, drot.w]}}
            (self.root / 'meta' / (stem + '.json')).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
            self.count, self.last_saved = n, time.monotonic()
            self.get_logger().info(f'已保存 {n}/{self.args.count}，图像时间差 {diff_ms:.2f} ms')
        except (TransformException, ValueError, OSError) as exc:
            self.get_logger().warning(f'本次未通过采集检查: {exc}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, help='新的采集批次目录')
    p.add_argument('--target-frame', required=True, help='TF 目标坐标系，现场核实后指定')
    p.add_argument('--rgb-topic', default='/aima/hal/sensor/rgbd_head_front/rgb_image')
    p.add_argument('--depth-topic', default='/aima/hal/sensor/rgbd_head_front/depth_image')
    p.add_argument('--info-topic', default='/aima/hal/sensor/rgbd_head_front/rgb_camera_info')
    p.add_argument('--depth-info-topic', default='/aima/hal/sensor/rgbd_head_front/depth_camera_info')
    p.add_argument('--max-sync-ms', type=float, default=50.0)
    p.add_argument('--interval', type=float, default=1.0)
    p.add_argument('--count', type=int, default=200)
    a = p.parse_args()
    if a.count <= 0 or a.interval < 0 or not (0 < a.max_sync_ms <= 50):
        p.error('count 须大于 0，interval 不得为负，同步阈值应在 (0, 50] ms。')
    rclpy.init()
    node = None
    try:
        node = Collector(a)
        while rclpy.ok() and node.count < a.count:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
