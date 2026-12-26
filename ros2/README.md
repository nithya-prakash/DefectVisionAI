# ROS 2 node for the defect detector

Runs the project's existing `Predictor` (ResNet18 classifier, temperature-scaled confidence, review threshold 0.74, PatchCore-lite anomaly score) as a ROS 2 Jazzy node in Docker: it subscribes to camera images and publishes one inspection result per frame.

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

**Tests:** 16 pass in the same image, also in CI (`ros2` job):
- image conversion: padded rows, `bgr8` and `mono8`, rejected sizes and encodings, lossless PNG;
- real ROS nodes in one process: every frame gets exactly one result with its own timestamp and frame id, a missing anomaly score is NaN, a broken frame or a model error is sent to review without stopping the node, and the simulated camera waits for a subscriber.

CI has no trained checkpoints, so these tests use a stand-in predictor; only `live_check.sh` uses the real models.

## How it works

- **Message** `InspectionResult.msg`: the input image's header (stamp and frame id, so a result can be matched to its frame), predicted class, confidence, `needs_human_review`, anomaly score, model version, processing time and an error string.
- **Fail-closed:** if a frame can't be converted or the model raises, the node still publishes a result, with `needs_human_review = true`, an empty class and the error. A part is never passed because inspection failed.
- **No cv_bridge:** `rgb8`, `bgr8` and `mono8` are converted with numpy, including drivers that pad rows. Other encodings are rejected. cv_bridge would add a second OpenCV build next to the one the project pins.
- **QoS:** reliable by default, with `best_effort:=true` for cameras that publish best effort. While one frame is being inspected, up to `queue_depth` (5) newer frames wait and older ones are dropped.
- **Same versions as the project:** Jazzy runs on Ubuntu 24.04 with Python 3.12 and numpy 1.26.4, which the project already pins. PyTorch and the project go into a venv that still sees ROS's Python packages.

## Limits

- Simulation only: no robot, real camera, hardware trigger or timing.
- One frame at a time on the CPU, about 0.4 s each here; frames that arrive faster are dropped (shown above).
- Each frame is re-encoded as PNG for the existing `Predictor`, which adds a little time.
- The node writes no heatmaps; there is no ROS 2 security (SROS2) and no lifecycle or composable node.
- The project's mypy check covers `src/` only, not the ROS code; ruff checks both.
