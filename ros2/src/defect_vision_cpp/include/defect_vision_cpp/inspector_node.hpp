// ROS 2 node in C++: the defect classifier on every camera frame, one InspectionResult per frame.
// A drop-in for the Python defect_inspector (same topics, message and review rule), without the anomaly score.
// Simulation only: tested with a simulated camera and recorded images, never on a robot or a real camera.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "defect_vision_cpp/classifier.hpp"
#include "defect_vision_interfaces/msg/inspection_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace defect_vision_cpp
{

class InspectorNode : public rclcpp::Node
{
public:
  // With no classifier, the node loads the ONNX model named by its model_path parameter.
  explicit InspectorNode(
    const rclcpp::NodeOptions & options = rclcpp::NodeOptions(),
    std::unique_ptr<Classifier> classifier = nullptr);
  ~InspectorNode() override;

  std::uint64_t frames_inspected() const {return frames_inspected_;}
  std::uint64_t frames_failed() const {return frames_failed_;}

private:
  void on_image(const sensor_msgs::msg::Image::ConstSharedPtr & msg);

  std::unique_ptr<Classifier> classifier_;
  std::vector<std::string> class_names_;
  double temperature_;
  double confidence_threshold_;
  int image_size_;
  std::string model_version_;
  std::uint64_t frames_inspected_ = 0;
  std::uint64_t frames_failed_ = 0;
  rclcpp::Publisher<defect_vision_interfaces::msg::InspectionResult>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
};

}  // namespace defect_vision_cpp
