"""Display SpotMicro URDF in RViz2 with joint_state_publisher (quick CAD/TF check)."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("spotmicro_ros2")
    urdf_path = os.path.join(pkg, "urdf", "spotmicro.urdf")
    rviz_path = os.path.join(pkg, "rviz", "spotmicro.rviz")
    with open(urdf_path, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    return LaunchDescription([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_desc}],
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", rviz_path],
        ),
    ])
