import os
from glob import glob
from setuptools import find_packages, setup

package_name = "spotmicro_ros2"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*.urdf")),
        (os.path.join("share", package_name, "meshes"), glob("meshes/*.stl")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
        (os.path.join("share", package_name, "models"), glob("models/*")),
    ],
    install_requires=["setuptools", "numpy", "scipy"],
    zip_safe=True,
    maintainer="SpotMicro Dev",
    maintainer_email="spotmicro@local.dev",
    description="SpotMicro ROS 2 MuJoCo RL/VMC simulation & ESP32/STM32 hardware bridge",
    license="MIT",
    entry_points={
        "console_scripts": [
            "spotmicro_sim_node = spotmicro_ros2.sim_node:main",
            "spotmicro_hw_node = spotmicro_ros2.hardware_bridge_node:main",
            "spotmicro_teleop = spotmicro_ros2.teleop_node:main",
        ],
    },
)
