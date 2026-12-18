#!/usr/bin/env python3
"""在独立的本机 ROS 域中验证 RGB-D 采集，不连接机器人。"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

ROOT = Path(__file__).resolve().parents[1]


def main():
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') != '222':
        raise SystemExit('必须使用隔离域 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=222')
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / 'capture'
        proc = subprocess.Popen([sys.executable, str(ROOT / 'scripts/common/capture_rgbd_ros2.py'), '--output', str(output), '--target-frame', 'smoke_target', '--rgb-topic', '/smoke/rgb', '--depth-topic', '/smoke/depth', '--info-topic', '/smoke/info', '--depth-info-topic', '/smoke/depth_info', '--count', '1', '--interval', '0'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        rclpy.init()
        node = Node('rack_capture_smoke_publisher')
        bridge = CvBridge()
        rgb_pub = node.create_publisher(Image, '/smoke/rgb', qos_profile_sensor_data)
        depth_pub = node.create_publisher(Image, '/smoke/depth', qos_profile_sensor_data)
        info_pub = node.create_publisher(CameraInfo, '/smoke/info', qos_profile_sensor_data)
        depth_info_pub = node.create_publisher(CameraInfo, '/smoke/depth_info', qos_profile_sensor_data)
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = 'smoke_target', 'smoke_camera'
        tf.transform.rotation.w = 1.0
        broadcaster = StaticTransformBroadcaster(node)
        try:
            start = time.monotonic()
            while time.monotonic() - start < 12 and proc.poll() is None:
                stamp = node.get_clock().now().to_msg()
                tf.header.stamp = stamp
                broadcaster.sendTransform(tf)
                rgb = bridge.cv2_to_imgmsg(np.full((16, 24, 3), 42, dtype=np.uint8), 'bgr8')
                depth = bridge.cv2_to_imgmsg(np.full((16, 24), 1234, dtype=np.uint16), '16UC1')
                info = CameraInfo()
                info.width, info.height = 24, 16
                info.k = [100.0, 0.0, 12.0, 0.0, 100.0, 8.0, 0.0, 0.0, 1.0]
                for msg in (rgb, depth, info):
                    msg.header.stamp = stamp
                    msg.header.frame_id = 'smoke_camera'
                info_pub.publish(info)
                depth_info_pub.publish(info)
                rgb_pub.publish(rgb)
                depth_pub.publish(depth)
                rclpy.spin_once(node, timeout_sec=0.1)
            try:
                out, _ = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.terminate()
                out, _ = proc.communicate(timeout=3)
                raise AssertionError('采集器未完成: ' + out)
            if proc.returncode != 0:
                raise AssertionError(f'采集器退出码 {proc.returncode}: {out}')
            meta = json.loads((output / 'meta/frame_000001.json').read_text())
            depth_array = cv2.imread(str(output / 'depth/frame_000001.png'), cv2.IMREAD_UNCHANGED)
            assert depth_array.dtype == np.uint16 and np.all(depth_array == 1234)
            assert meta['sync_diff_ms'] == 0 and meta['tf']['target_frame'] == 'smoke_target'
            assert meta['depth_camera_info']['k'][0] == 100 and meta['depth_alignment'] == '未确认'
            assert meta['depth_tf']['source_frame'] == 'smoke_camera'
            print('通过：隔离域接收 RGB、16 位深度、CameraInfo 和 TF，数据与时间戳检查正常。')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
