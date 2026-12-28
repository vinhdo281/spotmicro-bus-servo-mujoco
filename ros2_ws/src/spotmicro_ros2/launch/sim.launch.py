"""Launch SpotMicro MuJoCo RL/VMC Simulation + robot_state_publisher + optional RViz2."""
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
        DeclareLaunchArgument("rviz", default_value="true", description="Launch RViz2 3D visualization"),
        DeclareLaunchArgument("mujoco_viewer", default_value="false", description="Also open native MuJoCo 3D window"),
        DeclareLaunchArgument("terrain_map", default_value="false", description="Load 6-lane rough terrain heightfield"),
        DeclareLaunchArgument("start_mode", default_value="quad", description="Initial mode: quad | stand4 | biped | calib"),
        DeclareLaunchArgument("use_vmc", default_value="true", description="Enable StandVmc & 2-axis WalkVmc"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_desc}],
        ),
        Node(
            package="spotmicro_ros2",
            executable="spotmicro_sim_node",
            name="spotmicro_sim_node",
            output="screen",
            parameters=[{
                "terrain_map": LaunchConfiguration("terrain_map"),
                "mujoco_viewer": LaunchConfiguration("mujoco_viewer"),
                "start_mode": LaunchConfiguration("start_mode"),
                "use_vmc": LaunchConfiguration("use_vmc"),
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
