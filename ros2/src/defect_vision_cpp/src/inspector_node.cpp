#include "defect_vision_cpp/inspector_node.hpp"

#include <chrono>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace defect_vision_cpp
{

using defect_vision_interfaces::msg::InspectionResult;

InspectorNode::InspectorNode(const rclcpp::NodeOptions & options, std::unique_ptr<Classifier> classifier)
: rclcpp::Node("defect_inspector_cpp", options), classifier_(std::move(classifier))
{
  const auto input_topic = declare_parameter<std::string>("input_topic", "/camera/image_raw");
  const auto output_topic = declare_parameter<std::string>("output_topic", "/inspection/result");
  const auto queue_depth = declare_parameter<int>("queue_depth", 5);
  const auto best_effort = declare_parameter<bool>("best_effort", false);
  const auto model_path = declare_parameter<std::string>("model_path", "/app/models/onnx/defect_classifier.onnx");
  const auto threads = declare_parameter<int>("threads", 0);  // 0 = ONNX Runtime's default
  // No defaults for what belongs to the trained model: scripts/export_onnx.py writes them next to it.
  class_names_ = declare_parameter<std::vector<std::string>>(
    "class_names", std::vector<std::string>{});
  temperature_ = declare_parameter<double>("temperature", 0.0);
  confidence_threshold_ = declare_parameter<double>("confidence_threshold", -1.0);
  image_size_ = declare_parameter<int>("image_size", 0);
  model_version_ = declare_parameter<std::string>("model_version", "");
  if (class_names_.empty() || temperature_ <= 0.0 || confidence_threshold_ < 0.0 || image_size_ <= 0) {
    throw std::invalid_argument(
            "class_names, temperature, confidence_threshold and image_size must be set: pass "
            "--params-file models/onnx/inspector_params.yaml (written by scripts/export_onnx.py)");
  }

  if (!classifier_) {
    const auto start = std::chrono::steady_clock::now();
    classifier_ = make_onnx_classifier(model_path, image_size_, threads);
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
    RCLCPP_INFO(get_logger(), "model loaded in %.2f s", took.count());
  }

  // Camera drivers often publish best effort; a reliable subscriber would then get nothing, so it is a
  // parameter. Frames that arrive while one is being inspected wait in a queue of queue_depth; older ones drop.
  auto image_qos = rclcpp::QoS(rclcpp::KeepLast(queue_depth));
  if (best_effort) {
    image_qos.best_effort();
  } else {
    image_qos.reliable();
  }
  publisher_ = create_publisher<InspectionResult>(output_topic, 10);
  subscription_ = create_subscription<sensor_msgs::msg::Image>(
    input_topic, image_qos,
    [this](const sensor_msgs::msg::Image::ConstSharedPtr & msg) {on_image(msg);});
  RCLCPP_INFO(get_logger(), "inspecting %s -> %s", input_topic.c_str(), output_topic.c_str());
}

InspectorNode::~InspectorNode()
{
  RCLCPP_INFO(
    get_logger(), "%lu inspected, %lu failed",
    static_cast<unsigned long>(frames_inspected_), static_cast<unsigned long>(frames_failed_));
}

void InspectorNode::on_image(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
{
  const auto start = std::chrono::steady_clock::now();
  InspectionResult result;
  result.header = msg->header;
  result.anomaly_score = std::numeric_limits<float>::quiet_NaN();  // the anomaly model stays in Python
  try {
    const RgbImage rgb = to_rgb(msg->width, msg->height, msg->encoding, msg->step, msg->data);
    const std::vector<float> logits = classifier_->logits(resize_bilinear(rgb, image_size_, image_size_));
    if (logits.size() != class_names_.size()) {
      throw std::runtime_error(
              "the model returned " + std::to_string(logits.size()) + " logits for " +
              std::to_string(class_names_.size()) + " classes");
    }
    const Decision decision = decide(logits, temperature_, confidence_threshold_);
    result.predicted_class = class_names_[decision.class_index];
    result.confidence = decision.confidence;
    result.needs_human_review = decision.needs_review;
    result.model_version = model_version_;
    ++frames_inspected_;
  } catch (const std::exception & error) {
    // Fail-closed: the frame still gets a result, sent to review. A part is never passed because inspection failed.
    result.predicted_class = "";
    result.confidence = std::numeric_limits<float>::quiet_NaN();
    result.needs_human_review = true;
    result.error = error.what();
    ++frames_failed_;
    RCLCPP_ERROR(
      get_logger(), "frame %d.%09u not inspected, sent to review: %s",
      msg->header.stamp.sec, msg->header.stamp.nanosec, error.what());
  }
  const std::chrono::duration<float, std::milli> took = std::chrono::steady_clock::now() - start;
  result.processing_ms = took.count();
  publisher_->publish(result);
}

}  // namespace defect_vision_cpp
