"""Launch SpotMicro Real Robot Bridge (ROS 2 <-> ESP32 Wi-Fi <-> STM32H523) + RViz2 Digital Twin."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("spotmicro_ros2")
    urdf_path = os.path.join(pkg, "urdf", "spotmicro.urdf")
    rviz_path = os.path.join(pkg, "rviz", "spotmicro.rviz")
    with open(urdf_path, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    return LaunchDescription([
        DeclareLaunchArgument("esp32_url", default_value="http://192.168.4.1", description="ESP32 Wi-Fi Bridge URL"),
        DeclareLaunchArgument("poll_hz", default_value="10.0", description="Telemetry & velocity poll rate [Hz]"),
        DeclareLaunchArgument("rviz", default_value="true", description="Launch RViz2 live Digital Twin"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_desc}],
        ),
        Node(
            package="spotmicro_ros2",
            executable="spotmicro_hw_node",
            name="spotmicro_hw_node",
            output="screen",
            parameters=[{
                "esp32_url": LaunchConfiguration("esp32_url"),
                "poll_hz": LaunchConfiguration("poll_hz"),
            }],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_path],
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
    ])
