# Build context: repository root.   docker build -f ros2/Dockerfile -t defect-vision-ros .
# ROS 2 Jazzy (LTS) runs on Ubuntu 24.04 with Python 3.12 and numpy 1.26.4: the Python and numpy this repo already
# pins. That matters because ROS's compiled message code only works with the numpy it was built against.
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends python3-venv python3-pip libgl1 libglib2.0-0 \
    curl ros-jazzy-ament-cmake-gtest \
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

# ONNX Runtime's prebuilt C++ library for the C++ node (ros2/src/defect_vision_cpp), from the official GitHub
# release and checked against the release's SHA-256.
ARG ORT_VERSION=1.32.0
RUN set -e; \
    case "$(dpkg --print-architecture)" in \
      amd64) ort=x64; sha=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;; \
      arm64) ort=aarch64; sha=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;; \
      *) echo "no ONNX Runtime release for $(dpkg --print-architecture)" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/ort.tgz \
      "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ort}-${ORT_VERSION}.tgz"; \
    echo "${sha}  /tmp/ort.tgz" | sha256sum -c -; \
    mkdir -p /opt/onnxruntime && tar -xzf /tmp/ort.tgz -C /opt/onnxruntime --strip-components=1 && rm /tmp/ort.tgz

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
