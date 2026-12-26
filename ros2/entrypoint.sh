#!/bin/bash
# Load ROS 2 and this workspace, then run the given command.
set -e
source /opt/ros/jazzy/setup.bash
source /ros2_ws/install/setup.bash
exec "$@"
