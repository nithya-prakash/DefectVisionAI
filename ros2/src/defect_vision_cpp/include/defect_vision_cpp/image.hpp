// Image conversion, resizing and the review decision: plain C++ with no ROS or ONNX Runtime types, so the
// tests can check them directly.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace defect_vision_cpp
{

// Tightly packed 8-bit RGB, row by row (height x width x 3).
struct RgbImage
{
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

// sensor_msgs/Image fields to RGB. Supports rgb8, bgr8 and mono8 and drops the row padding some drivers add
// (step > width * channels). Anything that does not add up throws std::invalid_argument instead of guessing,
// with the same checks as the Python node's image_to_rgb.
RgbImage to_rgb(
  std::uint32_t width, std::uint32_t height, const std::string & encoding, std::uint32_t step,
  const std::vector<std::uint8_t> & data);

// Bilinear resize that gives the same bytes as Pillow's Image.resize(size, BILINEAR) for 8-bit RGB, which is
// what the classifier saw in training and evaluation (torchvision's Resize on a PIL image): a triangle filter
// widened by the scale factor (antialiasing when shrinking), fixed-point weights with 22 fractional bits, the
// horizontal pass first, then the vertical one.
RgbImage resize_bilinear(const RgbImage & image, int out_width, int out_height);

struct Decision
{
  int class_index = -1;
  float confidence = 0.0F;  // temperature-scaled softmax probability of class_index
  bool needs_review = true;
};

// Softmax of logits / temperature; the part goes to human review when the top probability is below the
// threshold. Throws std::invalid_argument for empty or non-finite logits or a temperature <= 0.
Decision decide(const std::vector<float> & logits, double temperature, double confidence_threshold);

}  // namespace defect_vision_cpp
