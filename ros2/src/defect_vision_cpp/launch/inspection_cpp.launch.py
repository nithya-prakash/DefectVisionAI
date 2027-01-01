"""Simulated camera (Python) + the C++ inspector:  ros2 launch defect_vision_cpp inspection_cpp.launch.py"""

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
            DeclareLaunchArgument("params_file", default_value="/app/models/onnx/inspector_params.yaml"),
            Node(
                package="defect_vision_cpp",
                executable="inspector",
                parameters=[LaunchConfiguration("params_file")],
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
