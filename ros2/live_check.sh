#!/bin/bash
# Live check with the real checkpoints. Run from the repository root after
#   docker build -f ros2/Dockerfile -t defect-vision-ros .
# Streams the 35 held-out test images through ROS 2 and compares every result with
# reports/metrics/review_policy_evaluation.json. Runs without network access. Exit code 0 = all match.
set -euo pipefail
IMAGES=${IMAGES:-data/raw/mvtec_ad_metal_nut/metal_nut/test}
docker run --rm --network none \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/reports/metrics:/app/reports/metrics:ro" \
  -v "$PWD/$IMAGES:/images:ro" \
  defect-vision-ros bash -c '
    set -m  # job control: a background job would otherwise ignore SIGINT
    ros2 run defect_vision_ros inspector & node=$!
    status=0
    ros2 run defect_vision_ros replay_check --images /images || status=$?
    # Ctrl-C the way a terminal does it: to the whole process group (ros2 run waits, the node shuts down).
    kill -INT -- -"$node"; wait "$node"
    exit "$status"'
