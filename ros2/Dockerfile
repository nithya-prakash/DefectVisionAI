# Build context: repository root.   docker build -f ros2/Dockerfile -t defect-vision-ros .
# ROS 2 Jazzy (LTS) runs on Ubuntu 24.04 with Python 3.12 and numpy 1.26.4: the Python and numpy this repo already
# pins. That matters because ROS's compiled message code only works with the numpy it was built against.
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends python3-venv python3-pip libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The detector's dependencies go into a venv that still sees the ROS Python packages (rclpy, launch, numpy).
RUN python3 -m venv --system-site-packages /opt/venv && chown -R ubuntu:ubuntu /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml constraints.txt ./
COPY src ./src
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e . -c constraints.txt \
    && pip install --no-cache-dir pytest -c constraints.txt
COPY configs ./configs

COPY ros2/src /ros2_ws/src
RUN . /opt/ros/jazzy/setup.sh && cd /ros2_ws \
    && colcon build --event-handlers console_cohesion- \
    && chown -R ubuntu:ubuntu /ros2_ws /app
COPY ros2/entrypoint.sh /entrypoint.sh

# The ubuntu user (uid 1000) ships with the Ubuntu 24.04 base image. ImageNet weights for both ResNet18 backbones
# are fetched at build time, so the container needs no internet at run time.
USER ubuntu
RUN python -c "import torchvision.models as m; m.resnet18(weights=m.ResNet18_Weights.IMAGENET1K_V1)"
ENTRYPOINT ["/entrypoint.sh"]
# Mount the trained checkpoints at /app/models and a folder of images at /images (and, for replay_check,
# reports/metrics at /app/reports/metrics). None of them are baked into the image.
CMD ["ros2", "launch", "defect_vision_ros", "inspection.launch.py"]
