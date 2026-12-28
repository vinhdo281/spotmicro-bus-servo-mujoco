"""Cross-platform ROS 2 Keyboard Teleop for SpotMicro (Windows + Linux).

Controls:
  W / S  : Forward / Backward (linear.x)
  A / D  : Strafe Left / Right with yaw-hold (linear.y)
  Q / E  : Turn Yaw Left / Right (angular.z)
  SPACE  : Stop (0, 0, 0)
  1      : 4-leg Walk mode ('quad')
  2      : 2-leg Stand/Walk mode ('biped')
  3      : Sit down from 2-leg ('sit')
  4      : Lie down ('lie')
  5      : 4-leg VMC Stand ('stand4')
  9      : Calibration 90-deg assembly pose ('mount90')
  0      : E-STOP ('estop')
  R      : Reset simulation ('reset')
  Ctrl+C : Quit
"""
from __future__ import annotations

import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

HELP = """
================ SpotMicro ROS 2 Teleop ================
  W / S   : Tien / Lui (vx)      Q / E : Xoay Trai / Phai (wz)
  A / D   : Di ngang Trai / Phai (vy, giu yaw)
  SPACE   : Dung muot (0, 0, 0)
  1       : Di 4 chan (quad)     2 : Dung 2 chan (biped)
  3       : Ngoi xuong (sit)     4 : Nam nghi (lie)
  5       : Dung 4 chan VMC      9 : Tu the lap 90 deg (calib)
  0       : E-STOP (cat luc!)    R : Reset mo phong
  Ctrl+C  : Thoat
========================================================
"""


def _read_key_nonblocking() -> str | None:
    if sys.platform == "win32":
        import msvcrt
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                msvcrt.getwch()
                return None
            return ch
        return None
    import select
    r, _, _ = select.select([sys.stdin], [], [], 0.0)
    if r:
        return sys.stdin.read(1)
    return None


class SpotMicroTeleop(Node):
    def __init__(self):
        super().__init__("spotmicro_teleop")
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_mode = self.create_publisher(String, "/spotmicro/mode", 10)
        self.pub_calib = self.create_publisher(String, "/spotmicro/calib_cmd", 10)
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.last_key_t = 0.0

    def send_mode(self, m: str):
        msg = String()
        msg.data = m
        self.pub_mode.publish(msg)
        print(f"\r[MODE] -> {m:12s}                                     ")

    def publish_vel(self):
        t = Twist()
        t.linear.x = float(self.vx)
        t.linear.y = float(self.vy)
        t.angular.z = float(self.wz)
        self.pub_cmd.publish(t)

    def run(self):
        print(HELP)
        old_tty = None
        if sys.platform != "win32":
            import termios, tty
            old_tty = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        try:
            while rclpy.ok():
                ch = _read_key_nonblocking()
                now = time.monotonic()
                if ch is not None:
                    if ch == "\x03":
                        break
                    k = ch.lower()
                    if k == "w":
                        self.vx, self.vy, self.wz = 0.30, 0.0, 0.0; self.last_key_t = now
                    elif k == "s":
                        self.vx, self.vy, self.wz = -0.20, 0.0, 0.0; self.last_key_t = now
                    elif k == "a":
                        self.vx, self.vy, self.wz = 0.0, 0.16, 0.0; self.last_key_t = now
                    elif k == "d":
                        self.vx, self.vy, self.wz = 0.0, -0.16, 0.0; self.last_key_t = now
                    elif k == "q":
                        self.vx, self.vy, self.wz = 0.0, 0.0, 0.60; self.last_key_t = now
                    elif k == "e":
                        self.vx, self.vy, self.wz = 0.0, 0.0, -0.60; self.last_key_t = now
                    elif k == " ":
                        self.vx = self.vy = self.wz = 0.0; self.last_key_t = now
                    elif k == "1":
                        self.send_mode("quad")
                    elif k == "2":
                        self.vx = self.vy = self.wz = 0.0; self.send_mode("biped")
                    elif k == "3":
                        self.vx = self.vy = self.wz = 0.0; self.send_mode("sit")
                    elif k == "4":
                        self.vx = self.vy = self.wz = 0.0; self.send_mode("lie")
                    elif k == "5":
                        self.vx = self.vy = self.wz = 0.0; self.send_mode("stand4")
                    elif k == "9":
                        self.vx = self.vy = self.wz = 0.0
                        self.send_mode("calib")
                        c = String(); c.data = '{"act":"pose","which":"mount90"}'
                        self.pub_calib.publish(c)
                    elif k == "0":
                        self.vx = self.vy = self.wz = 0.0; self.send_mode("estop")
                    elif k == "r":
                        self.vx = self.vy = self.wz = 0.0; self.send_mode("reset")
                # Keep publishing velocity at 20 Hz (latching until SPACE or another key)
                self.publish_vel()
                sys.stdout.write(f"\rcmd_vel: vx={self.vx:+.2f}  vy={self.vy:+.2f}  wz={self.wz:+.2f}   ")
                sys.stdout.flush()
                rclpy.spin_once(self, timeout_sec=0.05)
        finally:
            self.vx = self.vy = self.wz = 0.0
            self.publish_vel()
            if old_tty is not None:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
            print("\nTeleop exited cleanly.")


def main(args=None):
    rclpy.init(args=args)
    node = SpotMicroTeleop()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
