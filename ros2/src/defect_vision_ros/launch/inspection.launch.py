"""Simulated camera + inspector:  ros2 launch defect_vision_ros inspection.launch.py image_dir:=/images"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("image_dir", default_value="/images"),
            DeclareLaunchArgument("rate_hz", default_value="2.0"),
            DeclareLaunchArgument("loop", default_value="false"),
            DeclareLaunchArgument("project_root", default_value="/app"),
            Node(
                package="defect_vision_ros",
                executable="inspector",
                parameters=[{"project_root": LaunchConfiguration("project_root")}],
                output="screen",
            ),
            Node(
                package="defect_vision_ros",
                executable="camera_sim",
                parameters=[
                    {
                        "image_dir": LaunchConfiguration("image_dir"),
                        "rate_hz": LaunchConfiguration("rate_hz"),
                        "loop": LaunchConfiguration("loop"),
                    }
                ],
                output="screen",
            ),
        ]
    )
