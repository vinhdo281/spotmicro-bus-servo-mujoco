"""ROS 2 Hardware Bridge Node for SpotMicro: connects ROS 2 <-> ESP32 Wi-Fi Bridge <-> STM32H523.

Subscribes:
  /cmd_vel             (geometry_msgs/Twist) : linear.x (m/s), linear.y (strafe m/s), angular.z (rad/s)
  /spotmicro/mode      (std_msgs/String)     : stand4 | quad | biped | sit | lie | estop | mount90 | home0 | mid1500
  /spotmicro/calib_cmd (std_msgs/String)     : raw STM32 CLI command (e.g. 'goto 0 15', 'zero', 'save')

Publishes:
  /joint_states        (sensor_msgs/JointState) : real 12-DOF servo feedback from STM32
  /imu/data            (sensor_msgs/Imu)        : MPU6500 orientation (pitch/roll)
  /spotmicro/status    (std_msgs/String)        : raw 10 Hz JSON telemetry (voltage, mode, temp/hz, counts)
  /tf                  (odom -> base_link)      : live orientation for RViz2 Digital Twin
"""
from __future__ import annotations

import json
import math
import time
import urllib.request

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from spotmicro_ros2 import JOINT_NAMES

MODE_MAP = {
    "quad": "run",
    "run": "run",
    "stand4": "stand",
    "stand": "stand",
    "biped": "stand2",
    "stand2": "stand2",
    "sit": "sit2",
    "sit2": "sit2",
    "lie": "lie",
    "estop": "stop",
    "stop": "stop",
    "mount90": "mount90",
    "home0": "home0",
    "mid1500": "mid1500",
    "zero": "zero",
    "save": "save",
    "scan": "scan",
}


def euler_to_quat(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class SpotMicroHardwareNode(Node):
    def __init__(self):
        super().__init__("spotmicro_hw_node")
        self.declare_parameter("esp32_url", "http://192.168.4.1")
        self.declare_parameter("poll_hz", 10.0)
        self.declare_parameter("cmd_timeout_s", 0.7)
        self.declare_parameter("publish_tf", True)

        self.base_url = str(self.get_parameter("esp32_url").value).rstrip("/")
        self.cmd_timeout = float(self.get_parameter("cmd_timeout_s").value)
        self.publish_tf = bool(self.get_parameter("publish_tf").value)

        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_imu = self.create_publisher(Imu, "/imu/data", 10)
        self.pub_status = self.create_publisher(String, "/spotmicro/status", 10)
        self.tf_br = TransformBroadcaster(self)

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(String, "/spotmicro/mode", self._on_mode, 10)
        self.create_subscription(String, "/spotmicro/calib_cmd", self._on_calib_cmd, 10)

        self.cmd = [0.0, 0.0, 0.0]
        self.last_cmd_t = 0.0
        self.last_sent_zero = True
        self.connected = False

        hz = max(2.0, min(25.0, float(self.get_parameter("poll_hz").value)))
        self.create_timer(1.0 / hz, self._poll_and_send)
        self.get_logger().info(f"SpotMicro Hardware Bridge started -> {self.base_url} ({hz:.0f} Hz)")

    def _http_post(self, path: str, payload: dict) -> str | None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=0.35) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            return None

    def _http_get(self, path: str) -> str | None:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=0.35) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            return None

    def _on_cmd_vel(self, msg: Twist):
        self.cmd = [
            float(max(-0.35, min(0.45, msg.linear.x))),
            float(max(-0.20, min(0.20, msg.linear.y))),
            float(max(-0.80, min(0.80, msg.angular.z))),
        ]
        self.last_cmd_t = time.monotonic()
        self.last_sent_zero = False

    def _on_mode(self, msg: String):
        key = msg.data.strip().lower()
        stm_cmd = MODE_MAP.get(key, key)
        if stm_cmd:
            self.get_logger().info(f"Mode -> STM32: '{stm_cmd}'")
            self._http_post("/api/cmd", {"cmd": stm_cmd})

    def _on_calib_cmd(self, msg: String):
        raw = msg.data.strip()
        if not raw:
            return
        self.get_logger().info(f"Calib CLI -> STM32: '{raw}'")
        self._http_post("/api/cmd", {"cmd": raw})

    def _poll_and_send(self):
        now_mono = time.monotonic()
        # 1) Send velocity command or deadman stop
        if now_mono - self.last_cmd_t <= self.cmd_timeout:
            self._http_post("/api/v", {"vx": round(self.cmd[0], 3), "vy": round(self.cmd[1], 3), "wz": round(self.cmd[2], 3)})
        elif not self.last_sent_zero:
            self._http_post("/api/v", {"vx": 0.0, "vy": 0.0, "wz": 0.0})
            self.last_sent_zero = True

        # 2) Poll STM32 JSON telemetry via ESP32
        body = self._http_get("/api/status")
        if not body:
            if self.connected:
                self.connected = False
                self.get_logger().warn(f"Lost connection to ESP32 at {self.base_url}")
            return
        try:
            d = json.loads(body)
        except Exception:
            return
        if not self.connected:
            self.connected = True
            self.get_logger().info(f"Connected to ESP32! STM32 state={d.get('st')} V={d.get('v')}V")

        stamp = self.get_clock().now().to_msg()
        s_msg = String()
        s_msg.data = body
        self.pub_status.publish(s_msg)

        # JointState (q in degrees from STM32 JSON)
        q_deg = d.get("q", [0.0] * 12)
        if len(q_deg) == 12:
            js = JointState()
            js.header.stamp = stamp
            js.name = list(JOINT_NAMES)
            js.position = [math.radians(float(x)) for x in q_deg]
            self.pub_js.publish(js)

        # IMU & base_link tilt TF
        pitch = math.radians(float(d.get("p", 0.0)))
        roll = math.radians(float(d.get("r", 0.0)))
        qx, qy, qz, qw = euler_to_quat(roll, pitch, 0.0)
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        imu.orientation.x = qx
        imu.orientation.y = qy
        imu.orientation.z = qz
        imu.orientation.w = qw
        self.pub_imu.publish(imu)

        if self.publish_tf:
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = "odom"
            tf.child_frame_id = "base_link"
            tf.transform.translation.x = 0.0
            tf.transform.translation.y = 0.0
            tf.transform.translation.z = 0.185
            tf.transform.rotation.x = qx
            tf.transform.rotation.y = qy
            tf.transform.rotation.z = qz
            tf.transform.rotation.w = qw
            self.tf_br.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = SpotMicroHardwareNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
