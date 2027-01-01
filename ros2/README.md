# ROS 2 node for the defect detector

Runs the project's existing `Predictor` (ResNet18 classifier, temperature-scaled confidence, review threshold 0.74, PatchCore-lite anomaly score) as a ROS 2 Jazzy node in Docker: it subscribes to camera images and publishes one inspection result per frame. The same inspector also exists in C++ (rclcpp + ONNX Runtime), about 1.5 times faster per frame: see [C++ node](#c-node).

**Simulated only.** Frames come from a simulated camera node or a replay script reading the MVTec AD test images. It has **not been tested on a robot, a real camera or real hardware timing.**

```
camera_sim ──sensor_msgs/Image──▶ /camera/image_raw ──▶ defect_inspector ──▶ /inspection/result
(folder of images)                                        (Predictor, CPU)     defect_vision_interfaces/InspectionResult
```

## Run it

From the repository root, with the trained checkpoints in `models/checkpoints/` (see the main Quickstart):

```bash
docker build -f ros2/Dockerfile -t defect-vision-ros .
ros2/live_check.sh                                        # the check below; exit code 0 = all 35 match
docker run --rm -v "$PWD/models:/app/models:ro" -v "$PWD/data/raw/mvtec_ad_metal_nut/metal_nut/test:/images:ro" \
  defect-vision-ros ros2 launch defect_vision_ros inspection.launch.py rate_hz:=2.0
```

Checkpoints, images and the evaluation file are mounted read-only, not baked into the image. The ImageNet weights are fetched at build time, so the container runs with `--network none`.

## Result

`ros2/live_check.sh` publishes each of the 35 held-out test images once and compares the node's result with `reports/metrics/review_policy_evaluation.json`, where the same checkpoints scored the same images without ROS:

| Check | Result |
|---|---|
| Same class, confidence and review decision as the evaluation | **35 / 35** (largest confidence difference 0.0000016, anomaly scores identical) |
| Review routing | 20 reviewed, 15 auto-decided, 15 / 15 auto-decided correct (the evaluation: 20 and 15) |
| Time per frame in the node (PNG encode + inference), median / p95 | 346 to 438 ms / 467 to 775 ms over 4 runs |
| Launch file, simulated camera at 2 frames/s | 35 frames sent, 35 results |
| Same at 10 frames/s (faster than the node) | 35 frames sent, 15 results: the 20 older frames were dropped from the queue of 5 |

Measured on an Apple M4 Mac, CPU only, in Docker Desktop (arm64 Linux, 10 CPUs, 8 GB). Images are 700 × 700 RGB, about 1.5 MB per message. Output from one run:

```
[INFO] [defect_inspector]: models loaded in 8.8 s
ok  color/014.png    true=color    pred=color    conf=0.6942 review anomaly=5.530 493.4 ms
ok  scratch/014.png  true=scratch  pred=scratch  conf=0.5263 review anomaly=4.577 719.9 ms
ok  flip/014.png     true=flip     pred=flip     conf=0.9724 auto   anomaly=5.566 449.1 ms
...
"matching_evaluation": 35, "reviewed": 20, "auto_decided": 15, "auto_decided_correct": 15
[INFO] [defect_inspector]: 35 inspected, 0 failed
```

**Tests:** 17 Python tests pass in the same image, also in CI (`ros2` job):
- image conversion: padded rows, `bgr8` and `mono8`, rejected sizes and encodings, lossless PNG;
- real ROS nodes in one process: every frame gets exactly one result with its own timestamp and frame id, a missing anomaly score is NaN, a broken frame or a model error is sent to review without stopping the node, and the simulated camera waits for a subscriber;
- the replay check's rule for the C++ node: with no anomaly model, only a NaN score matches.

CI has no trained checkpoints, so these tests use a stand-in predictor; only `live_check.sh` uses the real models.

## How it works

- **Message** `InspectionResult.msg`: the input image's header (stamp and frame id, so a result can be matched to its frame), predicted class, confidence, `needs_human_review`, anomaly score, model version, processing time and an error string.
- **Fail-closed:** if a frame can't be converted or the model raises, the node still publishes a result, with `needs_human_review = true`, an empty class and the error. A part is never passed because inspection failed.
- **No cv_bridge:** `rgb8`, `bgr8` and `mono8` are converted with numpy, including drivers that pad rows. Other encodings are rejected. cv_bridge would add a second OpenCV build next to the one the project pins.
- **QoS:** reliable by default, with `best_effort:=true` for cameras that publish best effort. While one frame is being inspected, up to `queue_depth` (5) newer frames wait and older ones are dropped.
- **Same versions as the project:** Jazzy runs on Ubuntu 24.04 with Python 3.12 and numpy 1.26.4, which the project already pins. PyTorch and the project go into a venv that still sees ROS's Python packages.

## C++ node

`defect_vision_cpp` is the same inspector in C++17 with rclcpp. It uses the same topics, message and review rule, so it can replace the Python node without changing anything around it.

- **Model:** `scripts/export_onnx.py` exports the trained classifier to ONNX (45 MB) and writes the node's parameters next to it: class names, temperature 1.4568, review threshold 0.74. The node runs it with ONNX Runtime 1.32 on the CPU.
- **Same pixels as in training:** the resize is a C++ port of Pillow's bilinear resize, which the classifier saw in training and evaluation. Its output is identical, byte for byte, on all 35 test images. A resize inside the ONNX graph was tried first and moved confidences by up to 0.028.
- **Fail-closed:** a frame that can't be converted, a model error or the wrong number of outputs still publishes a result, with `needs_human_review = true`.
- **No anomaly score:** PatchCore-lite stays in Python, so `anomaly_score` is NaN. The review rule in use doesn't read it (the anomaly gate is disabled), so decisions are unaffected.

```bash
pip install -e ".[onnx]" && python scripts/export_onnx.py      # writes models/onnx/, checks 35 images
docker build -f ros2/Dockerfile -t defect-vision-ros .
NODE=cpp ros2/live_check.sh                                      # exit code 0 = all 35 match
docker run --rm -v "$PWD/models:/app/models:ro" -v "$PWD/data/raw/mvtec_ad_metal_nut/metal_nut/test:/images:ro" \
  defect-vision-ros ros2 launch defect_vision_cpp inspection_cpp.launch.py rate_hz:=2.0
```

Three runs of the 35 images per node, in one session on the same Mac as above:

| Node | Matches the evaluation (class, confidence, decision) | Time per frame in the node, median / p95 | Model load |
|---|---|---|---|
| **C++**, classifier | **35 / 35** in every run, largest confidence difference 0.0000023 | **85 to 94 ms** / 173 to 256 ms | **0.08 to 0.19 s** |
| Python, classifier only | 35 / 35 | 127 to 142 ms / 193 to 232 ms | 3.1 to 3.5 s |
| Python, classifier + anomaly score (as shipped) | 35 / 35 | 212 to 242 ms / 388 to 478 ms | 3.6 to 4.7 s |

The first two rows do the same work. The C++ node skips the PNG round trip and PyTorch's overhead. The Python times are lower than in the table above, which was measured on another day: Docker Desktop's speed varies. The launch file (Python simulated camera, C++ inspector, 2 frames/s) sent 35 frames, and the node inspected 35 with 0 failed.

**Tests:** 22 C++ tests (GoogleTest) run in CI after the Python ones:
- 15 cover image conversion, the resize (byte for byte against Pillow's own output) and the review rule;
- 7 run the real node in one process with a stand-in model: one result per frame with its own header, review below 0.74, a broken frame, a model error, the wrong number of outputs, and refusing to start without its parameters or model file.

The package is compiled with `-Wall -Wextra -Wpedantic -Werror`.

## Limits

- Simulation only: no robot, real camera, hardware trigger or timing.
- One frame at a time on the CPU, about 0.2 to 0.4 s each in Python and 0.1 s in C++; frames that arrive faster are dropped (shown above).
- The C++ node has no anomaly score and no heatmaps, and it has had no clang-tidy or sanitizer run.
- Each frame is re-encoded as PNG for the existing `Predictor`, which adds a little time.
- The node writes no heatmaps; there is no ROS 2 security (SROS2) and no lifecycle or composable node.
- The project's mypy check covers `src/` only, not the ROS code; ruff checks both.
